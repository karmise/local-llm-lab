"""Capture only the seven requests made by this disposable workspace."""

import json
from uuid import uuid4

import pytest

from models.memory import load_memory_profile


@pytest.fixture
def memory_profile(automation_root):
    return load_memory_profile(automation_root / "data", "TR-" + uuid4().hex[:8].upper())


@pytest.fixture
def workspace_template(workspace_template, memory_profile):
    return memory_configuration(workspace_template, memory_profile)


def memory_configuration(workspace_template: dict, memory_profile) -> dict:
    return {
            **workspace_template, "chatMode": "chat",
            "openAiHistory": memory_profile.history_limit,
            "openAiPrompt": memory_profile.prompt,
            "openAiTemp": 0}


@pytest.fixture
def capture_id():
    return uuid4().hex


@pytest.fixture
def memory_dialogue(
        rag_environment, automation_root, memory_profile, capture_id, authenticated_anythingllm_api, indexed_workspace,
        settings):
    directory = automation_root.parent / ".runtime/ollama-capture"
    sessions = {"A": uuid4().hex, "B": uuid4().hex}

    def exchanges():
        seen = set()
        for turn in memory_profile.turns:
            response = authenticated_anythingllm_api.workspaces.chat(
                    indexed_workspace["slug"], turn.question, mode="chat", session_id=sessions[turn.session],
                    timeout=settings.llm_timeout)
            files = set(directory.glob(f"{capture_id}-*.json"))
            if not seen.issubset(files) or len(files - seen) != 1:
                raise ValueError(f"{turn.name}: expected exactly one new request. Check compose.capture.yaml")
            path, = files - seen
            seen = files
            yield json.loads(path.read_bytes()), response

    return exchanges()
