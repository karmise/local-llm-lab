"""Compare verified control runs or factual F1 reports for one unchanged captured answer."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from evaluation.correctness import check_correctness_evidence
from evaluation.fact_inputs import fact_inputs
from evaluation.faithfulness import load_sample, replay_claims
from evaluation.judge_evidence import verify_context_calls, verify_factual_calls
from evaluation.judge_validation import label_mismatches, result_from_evidence, summarize_validation
from models.golden import load_golden_dataset
from models.judge_controls import JudgeControls, load_judge_controls, maximum_calls
from models.validation import require_text
from observation.evaluation_sample import write_sample


def _verify_row(row: dict, control: dict, report: dict) -> dict:
    if (row["id"] != control["id"] or row["control"] != control or row["metric"] != control["metric"]):
        raise ValueError("Judge comparison requires identical labelled inputs in catalog order")
    metric = control["metric"]
    calls = row["judge_calls"]
    model = report["judge_model"]
    if metric == "faithfulness":
        replay_claims(control["response"], control["retrieved_contexts"], calls, report["faithfulness_model"])
    elif metric == "factual_correctness":
        inputs = fact_inputs(control)
        if row.get("fact_inputs") != inputs:
            raise ValueError("Control attribution or fact inputs changed")
        verify_factual_calls(calls, model, inputs["facts"], control["reference"], inputs["question"])
    else:
        verify_context_calls(calls, model, control, recall=metric == "context_recall")
    checked = result_from_evidence(control, calls, row["result"]["value"])
    mismatches = label_mismatches(checked, control)
    if (checked != row["result"] or mismatches != row["mismatches"]
                or row["status"] != ("mismatch" if mismatches else "matched")):
        raise ValueError("Control summary differs from recorded calls and labels")
    return checked


def label_counts(control: dict, result: dict) -> dict:
    """An ambiguous or absent mapping is unresolved, never a correct verdict."""
    counts = {"correct": 0, "false_accept": 0, "false_reject": 0, "unresolved": 0}
    for field, labels in control["labels"].items():
        for index, label in enumerate(labels):
            if field == "verdicts":
                expected, observed = label, result[field][index]
            else:
                expected = label["verdict"]
                hits = [r["verdict"] for r in result[field] if re.search(label["pattern"], r["statement"], re.I)]
                if len(hits) != 1:
                    counts["unresolved"] += 1
                    continue
                observed = hits[0]
            key = "correct" if expected == observed else "false_accept" if observed else "false_reject"
            counts[key] += 1
    return counts


def checked_controls(report: dict, catalog: JudgeControls) -> dict:
    if (report["catalog_sha256"] != catalog.sha256 or report["golden_dataset_sha256"] != catalog.dataset_sha256
                or report["policy_sha256"] != catalog.policy_sha256 or report["catalog_version"] != catalog.version
                or len(report["results"]) != len(catalog.cases)
                or report["maximum_judge_calls"] != sum(map(maximum_calls, catalog.cases))):
        raise ValueError("Expected the complete bound control catalog")
    summary = summarize_validation(report["results"])
    if summary["counts"]["error"]:
        raise ValueError("Judge errors require inspection before a paired comparison")
    if any(report.get(k) != v for k, v in summary.items()):
        raise ValueError("Recorded judge validation summary changed")
    rows = []
    totals = {}
    for control, row in zip(catalog.cases, report["results"], strict=True):
        result = _verify_row(row, control, report)
        counts = label_counts(control, result)
        group = f"{control['metric']}/{control['case_id']}"
        total = totals.setdefault(group, dict.fromkeys(counts, 0))
        for key, value in counts.items():
            total[key] += value
        rows.append({
                "id": control["id"],
                "group": group,
                "score": result["value"],
                "status": row["status"],
                "labels": counts,
                "citation": row.get("fact_inputs", {}).get("citation"),
                "mismatches": row["mismatches"]})
    return {
            "status": summary["status"],
            "rows": rows,
            "labels_by_metric_and_case": totals,
            "faithfulness_model": require_text(report["faithfulness_model"], "claim checker"),
            "faithfulness_model_digest": require_text(report["faithfulness_model_digest"], "checker digest")}


def compare_reports(paths: list[Path], root: Path, sample_path: Path | None = None) -> dict:
    if not 1 <= len(paths) <= 4:
        raise ValueError("Compare one to four reports")
    dataset = load_golden_dataset(root / "golden-policy.json", root / "company-policy.txt")
    comparison = {
            "schema_version": 1,
            "golden_dataset_sha256": dataset.sha256,
            "runs": [],
            "review": [],
            "human_review": "pending",
            "threshold_decision": "retain_experimental_thresholds"}
    if sample_path is not None:
        sample, checksum = load_sample(sample_path)
        comparison.update(
                sample_sha256=checksum, question=sample["user_input"], answer=sample["response"],
                reference=sample["reference"], fact_inputs=fact_inputs(sample))
    else:
        catalog = load_judge_controls(root / "judge-validation.json", dataset, root / "company-policy.txt")
        comparison.update(catalog_sha256=catalog.sha256, labels="engineering_authored")
    for path in paths:
        raw = path.read_bytes()
        report = json.loads(raw)
        run = {
                "judge_model": require_text(report["judge_model"], "judge model"),
                "judge_model_digest": require_text(report["judge_model_digest"], "judge digest"),
                "report_sha256": hashlib.sha256(raw).hexdigest(),
                "ragas_version": report["ragas_version"]}
        if any(r["report_sha256"] == run["report_sha256"] for r in comparison["runs"]):
            raise ValueError("Duplicate judge report")
        if sample_path is not None:
            result = check_correctness_evidence(report, checksum, sample, dataset)
            if result["fact_inputs"] != comparison["fact_inputs"]:
                raise ValueError("Comparison requires question-aware factual evidence")
            run["same_generation_and_judge_model"] = sample["observation"]["request"]["model"] == run["judge_model"]
            run.update(score=result["value"], counts=result["counts"], case_id=result["golden_case_id"])
        else:
            run.update(checked_controls(report, catalog))
        comparison["runs"].append(run)
    if sample_path is None:
        for rows in zip(*(r["rows"] for r in comparison["runs"]), strict=True):
            if any(row["status"] != "matched" or row["labels"]["unresolved"] for row in rows):
                comparison["review"].append({"id": rows[0]["id"], "human_verdict": None, "reason": None})
    elif any(r["score"] < 1
            for r in comparison["runs"]) or comparison["fact_inputs"]["citation"]["status"] == "unobserved":
        comparison["review"].append({"id": comparison["sample_sha256"], "human_verdict": None, "reason": None})
    return comparison


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        comparison = compare_reports(args.reports, args.data, args.sample)
        write_sample(args.output, comparison)
    except (KeyError, ValueError, TypeError, OSError) as error:
        parser.error(f"Invalid comparison: {error}")
    print(f"Verified {len(comparison['runs'])} reports. Review candidates: {len(comparison['review'])}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
