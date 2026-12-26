"""Run the paired fixture with mock HTTP and SDK inputs. No global or manual workspace is used."""

import json
import shutil
from unittest.mock import Mock, call

import pytest
from requests import Response, Timeout

from builders.identities import TEST_MODEL
from builders.index_lifecycle import INDEX_FILE, PROFILE, REFUSAL, capture, hit, source
from config import Settings
from evaluation.index_lifecycle import index_failures
from fixtures.index_lifecycle import index_pair as index_pair
from fixtures.index_lifecycle import index_profile as index_profile
from fixtures.index_lifecycle import save_index_report as save_index_report

pytestmark = pytest.mark.unit


def reply(payload, status=200):
    response = Response()
    response.status_code = status
    response._content = json.dumps(payload).encode()
    return response


@pytest.fixture
def automation_root(tmp_path):
    root = tmp_path / "automation"
    (root / "data").mkdir(parents=True)
    shutil.copy(INDEX_FILE, root / "data")
    (tmp_path / ".runtime/ollama-capture").mkdir(parents=True)
    return root


@pytest.fixture
def settings():
    return Settings()


@pytest.fixture
def generation_model():
    return TEST_MODEL


@pytest.fixture
def generation_model_digest():
    return "offline-digest"


@pytest.fixture
def workspace_configuration():
    return {"chatModel": TEST_MODEL, "queryRefusalResponse": REFUSAL}


@pytest.fixture(autouse=True)
def select_mode(monkeypatch, pytestconfig, request):
    monkeypatch.setattr(pytestconfig.option, "run_index", getattr(request, "param", "full"))


@pytest.fixture
def authenticated_anythingllm_api():
    api = Mock()
    api.workspaces.create.side_effect = lambda name, config: reply({"workspace": {"name": name, "id": 1, "slug": name}})
    api.documents.create_folder.return_value = reply({"success": True})
    api.documents.upload.side_effect = lambda path, folder, **kw: reply({
            "success": True,
            "error": None,
            "documents": [{
            "location": f"{folder}/{path.name}.json",
            "title": kw["title"]}]})
    api.workspaces.update_embeddings.side_effect = lambda slug, **kw: reply({"workspace": {"slug": slug}})
    api.documents.delete_folder.return_value = reply({"success": True})
    api.documents.get_folder.side_effect = lambda folder: reply({"folder": folder, "documents": []}, 404)
    api.workspaces.delete.return_value = reply({})
    api.workspaces.get.return_value = reply({"workspace": []})
    return api


def observe(workspace):
    """Install a single synthetic document or an empty index, and emulate the same SDK call boundary."""
    api = workspace.api
    policy = workspace.policy
    docs = [{"docpath": workspace.location}] if policy else []
    api.workspaces.get.side_effect = [
            reply({"workspace": [{
            "slug": workspace.slug,
            "id": 1,
            "documents": docs,
            **workspace.configuration}]})]
    api.workspaces.search.return_value = reply({"results": [hit(policy)] if policy else []})

    def chat(slug, question, mode, **kwargs):
        answer = REFUSAL
        if policy or mode == "chat":
            observation = capture(policy) if policy else capture()
            observation["capture_id"] = workspace.capture_id
            path = workspace.capture_dir / f"{workspace.capture_id}-{api.workspaces.chat.call_count}.json"
            path.write_text(json.dumps(observation))
            answer = f"KGS {policy.amount}" if policy else "UNKNOWN"
        return reply({
                "type": "textResponse",
                "close": True,
                "error": None,
                "sources": [source(policy)] if policy else [],
                "textResponse": answer})

    api.workspaces.chat.side_effect = chat
    try:
        return workspace.observe()
    finally:
        api.workspaces.get.side_effect = None


@pytest.fixture
def paired_run(index_pair):
    a, b = index_pair
    a.replace(PROFILE.original)
    b.replace(PROFILE.neighbor)
    rows = {"initial/A": observe(a), "initial/B": observe(b)}
    a.replace(PROFILE.replacement)
    rows.update({"replaced/A": observe(a), "replaced/B": observe(b)})
    a.replace(None)
    rows.update({"deleted/A": observe(a), "deleted/B": observe(b)})
    return rows


def test_exact_mutations_and_fresh_sessions(paired_run, index_pair, save_index_report):
    a, b = index_pair
    assert a.slug != b.slug
    assert a.capture_id != b.capture_id
    old = f"{a.slug}/{PROFILE.original.title}.json"
    new = f"{a.slug}/{PROFILE.replacement.title}.json"
    control = f"{b.slug}/{PROFILE.neighbor.title}.json"
    assert a.api.workspaces.update_embeddings.call_args_list == [
            call(a.slug, adds=[old], deletes=[], timeout=180),
            call(b.slug, adds=[control], deletes=[], timeout=180),
            call(a.slug, adds=[new], deletes=[old], timeout=180),
            call(a.slug, adds=[], deletes=[new], timeout=180)]
    calls = a.api.workspaces.chat.call_args_list
    assert len(calls) == len({c.kwargs["session_id"] for c in calls}) == 7
    assert all(c.args[1] == PROFILE.question for c in calls)
    path, failures = save_index_report(paired_run)
    assert not failures
    report = json.loads(path.read_bytes())
    assert report["model_digest"] == "offline-digest"
    assert report["stages"]["deleted/A"]["query"]["sdk_calls"] == 0
    assert report["stages"]["deleted/A"]["chat"]["sdk_calls"] == 1


@pytest.mark.parametrize("select_mode", ["search"], indirect=True)
def test_search_does_not_generate(paired_run, authenticated_anythingllm_api, save_index_report):
    path, failures = save_index_report(paired_run)
    assert not failures
    assert json.loads(path.read_bytes())["model"] is None
    authenticated_anythingllm_api.workspaces.chat.assert_not_called()
    assert authenticated_anythingllm_api.workspaces.search.call_count == 6


def test_missing_control_revision_is_invalid(paired_run):
    paired_run["replaced/B"] = paired_run["replaced/A"]
    with pytest.raises(ValueError, match="revision mismatch"):
        index_failures(PROFILE, "full", paired_run)


def test_missing_empty_chat_probe_is_invalid(paired_run):
    del paired_run["deleted/A"]["chat"]
    with pytest.raises(ValueError, match="set of probes"):
        index_failures(PROFILE, "full", paired_run)


def test_report_keeps_every_error(paired_run, save_index_report):
    paired_run["initial/A"]["issues"]["search"] = "foreign document"
    paired_run["deleted/A"]["chat"]["issues"]["answer"] = "stale limit"
    path, failures = save_index_report(paired_run)
    assert failures == ["initial/A/index", "deleted/A/chat"]
    assert json.loads(path.read_bytes())["failures"] == failures


def test_timeout_is_recorded_once(index_pair):
    primary, _ = index_pair
    primary.api.workspaces.chat.side_effect = Timeout
    assert "timeout" in primary._ask("chat")["issues"]
    primary.api.workspaces.chat.assert_called_once()


def test_unfinished_generation_is_recorded_once(index_pair):
    primary, _ = index_pair
    primary.api.workspaces.chat.return_value = reply({"type": "abort"})
    assert "response" in primary._ask("chat")["issues"]
    primary.api.workspaces.chat.assert_called_once()
