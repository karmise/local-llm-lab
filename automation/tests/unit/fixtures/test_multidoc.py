"""Use fake API responses and a private pytest root for the multi-document workflow."""

import json
import shutil
from unittest.mock import Mock

import pytest
from requests import Response

from builders.golden import TEST_DATA
from config import Settings
from fixtures.multidoc import add_candidates as add_candidates
from fixtures.multidoc import measure_search as measure_search
from fixtures.multidoc import save_multidoc as save_multidoc
from fixtures.multidoc import source_profile as source_profile
from fixtures.multidoc import workspace_template as workspace_template

pytestmark = pytest.mark.unit


@pytest.fixture(scope="session")
def automation_root(tmp_path_factory):
    lab = tmp_path_factory.mktemp("lab")
    shutil.copytree(TEST_DATA, lab / "automation/data")
    (lab / "config").mkdir()
    (lab / "config/workspace.json").write_text(
            json.dumps({
            "chatModel": "test",
            "openAiPrompt": "Base",
            "topN": 4,
            "similarityThreshold": 0.25}))
    return lab / "automation"


@pytest.fixture
def settings():
    return Settings()


@pytest.fixture
def indexed_workspace():
    return {"slug": "temporary"}


@pytest.fixture
def document_folder():
    return "temporary"


def reply(payload):
    response = Response()
    response.status_code = 200
    response._content = json.dumps(payload).encode()
    return response


@pytest.fixture
def authenticated_anythingllm_api():
    client = Mock()
    client.documents.upload.side_effect = lambda path, folder, **kw: reply({
            "documents": [{
            "location": f"{folder}/{path.name}",
            "title": kw["title"]}],
            "success": True,
            "error": None})
    client.workspaces.add_documents.return_value = reply({"workspace": {"slug": "temporary"}})
    client.workspaces.search.return_value = reply({"results": []})
    return client


def test_adds_only_competitors_in_the_owned_folder(source_profile, authenticated_anythingllm_api, add_candidates):
    add_candidates()
    requests = authenticated_anythingllm_api.documents.upload.call_args_list
    expected = set(source_profile.documents) - {source_profile.active.title}
    assert {r.kwargs["title"] for r in requests} == expected
    assert len(requests) == 4
    for request in requests:
        path, folder = request.args
        assert folder == "temporary"
        assert request.kwargs["filename"] == f"temporary-{path.name}"
        assert path.read_text() == source_profile.documents[path.name].text
    indexed = authenticated_anythingllm_api.workspaces.add_documents.call_args.args
    assert indexed[0] == "temporary"
    assert set(indexed[1]) == {f"temporary/{name}" for name in expected}


def test_search_no_chat_and_save_evidence(
        source_profile, workspace_template, measure_search, authenticated_anythingllm_api, save_multidoc,
        automation_root):
    case = source_profile.cases[0]
    search = measure_search(case)
    client = authenticated_anythingllm_api.workspaces
    client.search.assert_called_once_with("temporary", case.question, top_n=4, score_threshold=0.25, timeout=180.0)
    client.chat.assert_not_called()
    assert search["raw"]["complete_rank"] is None
    assert workspace_template["openAiPrompt"] == "Base\n" + source_profile.prompt
    path = save_multidoc("search", {"search": search})
    report = json.loads(path.read_text())
    assert path.parent == automation_root / "reports/multidoc"
    assert report["profile_sha256"] == source_profile.sha256
    assert report["search"] == search
    assert save_multidoc("search", {"search": search}) != path
