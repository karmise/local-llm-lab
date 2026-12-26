"""Drive the live session and capture wiring without an application or model."""

import json
import shutil
from unittest.mock import Mock

import pytest

from builders.golden import TEST_DATA
from config import Settings
from fixtures.memory import capture_id as capture_id
from fixtures.memory import memory_configuration
from fixtures.memory import memory_dialogue as memory_dialogue
from fixtures.memory import memory_profile as memory_profile

pytestmark = pytest.mark.unit


@pytest.fixture(scope="session")
def automation_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("memory")
    shutil.copytree(TEST_DATA, root / "automation/data")
    (root / ".runtime/ollama-capture").mkdir(parents=True)
    return root / "automation"


@pytest.fixture
def rag_environment():
    return None


@pytest.fixture
def indexed_workspace():
    return {"slug": "temporary"}


@pytest.fixture
def settings():
    return Settings()


@pytest.fixture
def authenticated_anythingllm_api(automation_root, capture_id):
    client = Mock()
    directory = automation_root.parent / ".runtime/ollama-capture"

    def send(*args, **kwargs):
        index = client.workspaces.chat.call_count
        (directory / f"{capture_id}-{index}.json").write_text(json.dumps({"index": index}))
        return index

    client.workspaces.chat.side_effect = send
    return client


@pytest.fixture
def workspace_template(memory_profile):
    return memory_configuration({"chatModel": "test", "chatMode": "query", "openAiHistory": 0}, memory_profile)


def test_capture_is_sequential_and_sessions_are_distinct(
        memory_dialogue, authenticated_anythingllm_api, workspace_configuration, memory_profile, capture_id):
    assert workspace_configuration["chatMode"] == "chat"
    assert workspace_configuration["openAiHistory"] == 4
    assert workspace_configuration["openAiPrompt"].endswith(f"[LLM_TESTKIT_CAPTURE:{capture_id}]")
    chat = authenticated_anythingllm_api.workspaces.chat
    chat.assert_not_called()
    assert list(memory_dialogue) == [({"index": n}, n) for n in range(1, 8)]
    calls = chat.call_args_list
    sessions = [call.kwargs["session_id"] for call in calls]
    a, b = sessions[0], sessions[4]
    assert a != b
    assert sessions == [a, a, a, a, b, a, b]
    assert all(call.kwargs["mode"] == "chat" for call in calls)
    assert [call.args for call in calls] == [("temporary", turn.question) for turn in memory_profile.turns]


@pytest.mark.parametrize("count", [0, 2])
def test_missing_or_duplicate_capture_stops_immediately(
        memory_dialogue, authenticated_anythingllm_api, automation_root, capture_id, count):
    chat = authenticated_anythingllm_api.workspaces.chat
    directory = automation_root.parent / ".runtime/ollama-capture"

    def send(*args, **kwargs):
        for n in range(count):
            (directory / f"{capture_id}-{n}.json").write_text("{}")

    chat.side_effect = send
    with pytest.raises(ValueError, match="exactly one new request"):
        list(memory_dialogue)
    chat.assert_called_once()
