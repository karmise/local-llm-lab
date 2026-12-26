"""Exercise the real run fixture, including failure isolation and fresh sessions."""

import json
from unittest.mock import Mock

import pytest
from requests import Response, Timeout

from builders.anythingllm import chat_reply
from builders.robustness import MODELS, PROFILE, trial_record
from config import Settings
from fixtures.robustness import paired_run as paired_run
from fixtures.robustness import run_trial
from models.robustness import plan
from reporting.robustness import evaluate_run

pytestmark = pytest.mark.unit

TRIALS = plan(PROFILE, "smoke", MODELS, 2)


@pytest.fixture
def automation_root(tmp_path):
    (tmp_path / ".runtime/ollama-capture").mkdir(parents=True)
    return tmp_path / "automation"


@pytest.fixture
def robustness_profile():
    return PROFILE


@pytest.fixture
def workspace_template():
    return {"openAiHistory": 10, "openAiTemp": 0.5}


@pytest.fixture
def settings():
    return Settings()


@pytest.fixture
def ollama_models():
    return [{"name": m, "digest": f"digest-{m}"} for m in MODELS]


@pytest.fixture(autouse=True)
def configure(monkeypatch, pytestconfig):
    monkeypatch.setattr(pytestconfig.option, "run_robustness", "smoke")
    monkeypatch.setattr(pytestconfig.option, "rag_models", list(MODELS))
    monkeypatch.setattr(pytestconfig.option, "rag_repeat", 2)


def reply(payload):
    response = Response()
    response.status_code = 200
    response._content = json.dumps(payload).encode()
    return response


@pytest.fixture
def authenticated_anythingllm_api(automation_root):
    api = Mock()
    client = api.workspaces
    workspaces = {}
    directory = automation_root.parent / ".runtime/ollama-capture"

    def create(name, configuration):
        workspace = {**configuration, "id": len(workspaces) + 1, "name": name, "slug": name}
        workspaces[name] = workspace
        return reply({"workspace": workspace})

    def remove(slug):
        del workspaces[slug]
        return reply({})

    def chat(slug, message, *, mode, session_id, timeout, documents):
        index = client.chat.call_count
        trial = TRIALS[index - 1]
        assert message == trial.question
        assert mode == "chat"
        assert [text for name, text in documents] == [d.text for d in trial.documents]
        workspace = workspaces[slug]
        assert workspace["chatModel"] == trial.model
        marker = workspace["openAiPrompt"].split("LLM_TESTKIT_CAPTURE:")[1].rstrip("]")
        capture = trial_record(trial, index)["capture"]
        capture["capture_id"] = marker
        (directory / f"{marker}-{index}.json").write_text(json.dumps(capture))
        return chat_reply(trial.case.reference)

    client.create.side_effect = create
    client.delete.side_effect = remove
    client.get.side_effect = lambda slug: reply({"workspace": [workspaces[slug]] if slug in workspaces else []})
    client.chat.side_effect = chat
    yield api
    assert not workspaces


def test_all_twenty_attempts_use_fresh_chats_and_replay(paired_run, authenticated_anythingllm_api):
    client = authenticated_anythingllm_api.workspaces
    result = evaluate_run(paired_run, PROFILE)
    assert result["counts"] == {"passed": 20}
    assert client.create.call_count == 4
    assert client.chat.call_count == 20
    assert len({call.kwargs["session_id"] for call in client.chat.call_args_list}) == 20
    assert len(result["pairs"]) == 16


def test_timeout_is_recorded_without_retry(tmp_path):
    api = Mock()
    api.workspaces.chat.side_effect = Timeout
    record = run_trial(api, Settings(), tmp_path, "slug", "capture", TRIALS[0])
    assert record["error"] == "Timeout"
    api.workspaces.chat.assert_called_once()


@pytest.mark.parametrize(("text", "reason"), [("", "Malformed SDK"), ("null", "Malformed SDK"),
        ('{"request":{"messages":[]}}', "without history")])
def test_capture_failure_is_recorded_without_leaking_raw_output(tmp_path, text, reason):
    api = Mock()

    def chat(*args, **kwargs):
        (tmp_path / "capture-one.json").write_text(text)
        return chat_reply("<think>private fixture text</think>Final.")

    api.workspaces.chat.side_effect = chat
    record = run_trial(api, Settings(), tmp_path, "slug", "capture", TRIALS[0])
    assert reason in record["error"]
    assert "private fixture text" not in json.dumps(record)
    assert record["answer"] == "Final."


def test_incomplete_answer_is_not_a_model_verdict(tmp_path):
    api = Mock()
    api.workspaces.chat.return_value = reply({"type": "abort"})
    record = run_trial(api, Settings(), tmp_path, "slug", "capture", TRIALS[0])
    assert record["error"] == "Incomplete chat response"
