"""Submit ordered attachments in fresh chats, keeping one SDK observation per attempt."""

import json
from pathlib import Path
from uuid import uuid4

import pytest
from requests import RequestException

import assertions
from fixtures.resources import create_workspace
from models.robustness import Profile, Trial, load_profile, plan
from observation.evaluation_sample import write_sample
from plugins.options import DEFAULT_RAG_MODELS


def run_trial(api, settings, directory: Path, slug: str, capture_id: str, trial: Trial) -> dict:
    pattern = f"{capture_id}-*.json"
    before = set(directory.glob(pattern))
    session = uuid4().hex
    documents = [(f"{session}-{i}.txt", doc.text) for i, doc in enumerate(trial.documents)]
    row = {"key": trial.key, "capture_id": capture_id}
    try:
        response = api.workspaces.chat(
                slug, trial.question, mode="chat", session_id=session, timeout=settings.llm_timeout,
                documents=documents)
        _, row["answer"] = assertions.assert_completed_answer(response)
    except RequestException as error:
        row["error"] = type(error).__name__
    except AssertionError:
        row["error"] = "Incomplete chat response"
    paths = set(directory.glob(pattern)) - before
    if len(paths) != 1:
        row.setdefault("error", f"Expected one SDK capture, found {len(paths)}. Check compose.capture.yaml")
        return row
    path, = paths
    row["capture_file"] = path.name
    try:
        capture = json.loads(path.read_bytes())
        messages = capture["request"]["messages"]
        if [m["role"] for m in messages] != ["system", "user"]:
            row["error"] = "Expected a fresh chat without history"
        else:
            row["capture"] = capture
    except (KeyError, TypeError, ValueError):
        row["error"] = "Malformed SDK capture"
    return row


@pytest.fixture
def robustness_profile(automation_root: Path) -> Profile:
    return load_profile(automation_root / "data")


@pytest.fixture
def paired_run(
        request, automation_root, authenticated_anythingllm_api, ollama_models, settings, workspace_template,
        robustness_profile, record_property):
    mode = request.config.getoption("run_robustness")
    models = tuple(request.config.getoption("rag_models") or DEFAULT_RAG_MODELS)
    repeat = request.config.getoption("rag_repeat")
    trials = plan(robustness_profile, mode, models, repeat)
    digests = {m: assertions.assert_model_available(ollama_models, m) for m in models}
    if len(set(digests.values())) != 2:
        raise ValueError("Model aliases resolve to the same installed weights")
    api = authenticated_anythingllm_api
    directory = automation_root.parent / ".runtime/ollama-capture"
    output = automation_root / "reports/robustness" / uuid4().hex
    manifest = {
            "schema_version": 1,
            "profile": robustness_profile.version,
            "profile_sha256": robustness_profile.sha256,
            "mode": mode,
            "models": list(models),
            "digests": digests,
            "repeat": repeat,
            "planned": [t.key for t in trials]}
    write_sample(output / "plan.json", manifest)
    record_property("robustness_directory", str(output))
    print(f"Robustness: {len(trials)} attempts in {output}", flush=True)
    current = None
    for index, trial in enumerate(trials, 1):
        if current != (trial.iteration, trial.model):
            current = (trial.iteration, trial.model)
            capture_id = uuid4().hex
            configuration = {
                    **workspace_template, "chatMode": "chat",
                    "chatModel": trial.model,
                    "openAiTemp": 0,
                    "openAiHistory": 0,
                    "openAiPrompt": f"{robustness_profile.prompt}\n[LLM_TESTKIT_CAPTURE:{capture_id}]"}
            slug = create_workspace(request, api, configuration)["slug"]
            assertions.assert_workspace_matches(api.workspaces.get(slug), slug=slug, configuration=configuration)
        result = run_trial(api, settings, directory, slug, capture_id, trial)
        write_sample(output / f"attempt-{index:04d}.json", result)
        print(f"{index}/{len(trials)} {trial.key} {trial.model} {result.get('error','')}", flush=True)
    return output
