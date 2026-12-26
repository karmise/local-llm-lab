"""Expose judge/reference disagreement candidates from verified saved benchmarks."""

import argparse
import hashlib
import json
from pathlib import Path

from evaluation.benchmark import EVIDENCE_METRICS
from models.validation import require_object, require_text
from observation.evaluation_sample import write_sample
from reporting.benchmark_evidence import load_saved_benchmark


def review_benchmark(path: Path) -> dict:
    benchmark = load_saved_benchmark(path)
    root = path.parent
    rows = []
    for case in benchmark["results"]:
        # Ungated metrics never fail a run, so an imperfect one is still shown for human review.
        failures = [
                dimension for dimension in case.get("dimensions", []) if dimension.get("metric") and (
                dimension["status"] in {"failed", "error"} or
                (dimension["status"] == "measured" and dimension["value"] < 1))]
        evidence = {}
        for name, metrics in EVIDENCE_METRICS.items():
            if any(dimension.get("metric") in metrics for dimension in failures):
                source = root / case["artifact_directory"] / f"{name}.json"
                raw = source.read_bytes()
                original = json.loads(raw)
                evidence[name] = {
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "result": original.get("result"),
                        "error": original.get("error"),
                        "judge_model": original.get("judge_model"),
                        "judge_model_digest": original.get("judge_model_digest")}
        deterministic = case.get("dimensions", [])[:2]
        rows.append({
                "case_id": case["case_id"],
                "model": case["model"],
                "sample_sha256": case.get("sample_sha256"),
                "question": case.get("question"),
                "reference": case.get("reference"),
                "answer": case.get("answer"),
                "generation_status": case.get("generation_status"),
                "deterministic_checks": deterministic,
                "failed_semantic_dimensions": failures,
                "assessment": "judge_reference_disagreement_candidate" if failures and len(deterministic) == 2
                and all(dimension["status"] == "passed" for dimension in deterministic)
                and case.get("generation_status") == "passed" and not case.get("error") else "no_automatic_assessment",
                "evidence": evidence,
                "human_verdict": None,
                "reason": None})
    return {
            "schema_version": 1,
            "benchmark_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "policy_sha256": benchmark["manifest"]["policy_sha256"],
            "golden_dataset_sha256": benchmark["manifest"]["golden_dataset_sha256"],
            "original_benchmark_status": benchmark["status"],
            "human_review": "pending",
            "threshold_decision": "retain_experimental_thresholds",
            "rows": rows,
            "interpretation": "Passing fact/source rules do not prove answer correctness. Candidates need contextual "
            "review; this report does not override failures, approve a judge or change any source artifact."}


def apply_decisions(report: dict, decisions: dict) -> dict:
    """Copy only the reviewer verdict and reason from a review worksheet into a freshly verified report."""
    if require_object(decisions, "Decisions").get("benchmark_sha256") != report["benchmark_sha256"]:
        raise ValueError("Review belongs to another benchmark")
    rows = decisions.get("rows")
    if not isinstance(rows, list):
        raise ValueError("Review decisions require rows")
    candidates = {
            r["sample_sha256"]
            for r in report["rows"] if r["assessment"] == "judge_reference_disagreement_candidate"}
    accepted = {}
    for row in rows:
        require_object(row, "Decision")
        verdict = row.get("human_verdict")
        if verdict is None and row.get("reason") is None:
            continue
        key = require_text(row.get("sample_sha256"), "sample checksum")
        if key not in candidates or key in accepted:
            raise ValueError("Unknown or duplicate review candidate")
        if verdict not in ("answer_error", "judge_error", "reference_error", "uncertain"):
            raise ValueError("Unknown review verdict")
        accepted[key] = {"human_verdict": verdict, "reason": require_text(row.get("reason"), "Review reason")}
    if not accepted:
        raise ValueError("No review decisions supplied")
    status = "recorded" if candidates == accepted.keys() else "partial"
    return {
            **report, "human_review": status,
            "rows": [{
            **r,
            **accepted.get(r["sample_sha256"], {})} for r in report["rows"]]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--decisions", type=Path, help="Edited worksheet with verdicts and reasons")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new file")
    try:
        report = review_benchmark(args.benchmark)
        if args.decisions:
            report = apply_decisions(report, json.loads(args.decisions.read_text()))
    except (ValueError, OSError, KeyError, TypeError, AssertionError) as error:
        parser.error(f"Cannot review invalid benchmark evidence: {error}")
    write_sample(args.output, report)
    count = sum(row["assessment"] == "judge_reference_disagreement_candidate" for row in report["rows"])
    print(
            f"Verified benchmark: {report['original_benchmark_status']}; disagreement candidates: {count}; "
            f"human review {report['human_review']}. Saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
