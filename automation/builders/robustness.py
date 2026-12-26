"""Independent offline evidence for the controlled AnythingLLM request format."""

import json

from builders.golden import TEST_DATA
from models.robustness import Trial, load_profile, plan

PROFILE = load_profile(TEST_DATA)
MODELS = ("primary", "comparison")


def trial_record(trial: Trial, index: int) -> dict:
    capture_id = f"{trial.iteration:030d}{MODELS.index(trial.model):02d}"
    first, second = trial.documents
    prompt = (
            f"{PROFILE.prompt}\nContext:\n[CONTEXT 0]:\n{first.text}\n[END CONTEXT 0]\n\n"
            f"[CONTEXT 1]:\n{second.text}\n[END CONTEXT 1]\n\n")
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": trial.question}]
    request = {
            "messages": messages,
            "model": trial.model,
            "stream": False,
            "options": {
            "num_ctx": 8192,
            "temperature": 0}}
    capture = {"schema_version": 2, "boundary": "ollama-sdk-chat", "capture_id": capture_id, "request": request}
    return {
            "key": trial.key,
            "capture_id": capture_id,
            "capture_file": f"{capture_id}-{index}.json",
            "capture": capture,
            "answer": trial.case.reference}


def write_run(directory, repeat=1, mode="smoke"):
    trials = plan(PROFILE, mode, MODELS, repeat)
    manifest = {
            "schema_version": 1,
            "mode": mode,
            "profile": PROFILE.version,
            "profile_sha256": PROFILE.sha256,
            "models": list(MODELS),
            "repeat": repeat,
            "digests": {
            "primary": "a",
            "comparison": "b"},
            "planned": [t.key for t in trials]}
    (directory / "plan.json").write_text(json.dumps(manifest))
    for index, trial in enumerate(trials, 1):
        (directory / f"attempt-{index:04d}.json").write_text(json.dumps(trial_record(trial, index)))


def patch_json(path, **fields):
    data = json.loads(path.read_bytes())
    data.update(fields)
    path.write_text(json.dumps(data))
