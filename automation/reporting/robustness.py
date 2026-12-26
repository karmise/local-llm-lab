"""Rebuild a paired robustness report offline from the predeclared plan and individual attempts."""

import argparse
import hashlib
import json
from pathlib import Path

from evaluation.robustness import assess, summarize
from helpers.paths import AUTOMATION_ROOT
from models.robustness import Profile, load_profile, plan
from models.validation import load_catalog, require_object, require_text
from observation.evaluation_sample import write_sample
from reporting.robustness_html import write_html


def evaluate_run(directory: Path, profile: Profile) -> dict:
    manifest = load_catalog((directory / "plan.json").read_bytes(), "robustness run")
    if manifest.get("profile_sha256") != profile.sha256 or manifest.get("profile") != profile.version:
        raise ValueError("Robustness profile mismatch")
    models = manifest.get("models")
    if not isinstance(models, list) or len(models) != 2:
        raise ValueError("Expected two generation models")
    digests = require_object(manifest.get("digests"), "model digests")
    for model in models:
        require_text(digests.get(require_text(model, "model")), "model digest")
    if set(digests) != set(models) or len(set(digests.values())) != 2:
        raise ValueError("Expected distinct installed models")
    trials = plan(profile, manifest.get("mode"), tuple(models), manifest.get("repeat"))
    if manifest.get("planned") != [trial.key for trial in trials]:
        raise ValueError("Altered attempt plan")
    files = [directory / f"attempt-{i:04d}.json" for i in range(1, len(trials) + 1)]
    if set(directory.glob("attempt-*.json")) != set(files):
        raise ValueError("Missing or extra attempt files")
    seen = set()
    workspace_ids = {}
    attempts = []
    settings = None
    for path, trial in zip(files, trials, strict=True):
        raw = path.read_bytes()
        evidence = require_object(json.loads(raw), "attempt")
        workspace = (trial.iteration, trial.model)
        capture_id = require_text(evidence.get("capture_id"), "capture ID")
        if workspace_ids.setdefault(workspace, capture_id) != capture_id:
            raise ValueError("Workspace changed during a repetition")
        if "capture" in evidence:
            filename = require_text(evidence.get("capture_file"), "capture filename")
            if filename in seen or not filename.startswith(f"{capture_id}-"):
                raise ValueError("Reused or mismatched capture filename")
            seen.add(filename)
        row = assess(profile, trial, evidence)
        if "settings" in row:
            current = row.pop("settings")
            if settings is None:
                settings = current
            elif settings != current:
                row.update(status="error", reason="SDK generation settings changed within the run")
        row.update(file=path.name, sha256=hashlib.sha256(raw).hexdigest())
        attempts.append(row)
    if len(set(workspace_ids.values())) != len(workspace_ids):
        raise ValueError("Expected independent workspaces for each model and repetition")
    return {"plan": manifest, "settings": settings, **summarize(attempts)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, help="Write a new report without overwriting existing evidence")
    parser.add_argument("--html", type=Path, help="Write a new side-by-side HTML review")
    args = parser.parse_args()
    try:
        report = evaluate_run(args.directory, load_profile(AUTOMATION_ROOT / "data"))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    saved = args.directory / "report.json"
    if saved.exists() and json.loads(saved.read_bytes()) != report:
        parser.error("Saved report differs from the recomputed results")
    if args.html:
        write_html(args.html, report)
    if args.output:
        write_sample(args.output, report)
    print(json.dumps({key: report[key] for key in ("counts", "by_kind", "by_factor", "failures")}, indent=2))
    if report["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
