"""Paired control and application comparisons only use verified, identical inputs."""

import asyncio
import hashlib
import json
from unittest.mock import Mock

import pytest

from builders.benchmark import make_metric_evidence
from builders.golden import PAID_LEAVE, TEST_DATA, make_paid_leave_sample
from builders.identities import TEST_MODEL
from builders.judge_validation import control, control_outputs, curated_controls
from builders.ollama import chat_response, recorded_factual, text_reply
from builders.optional import load_ollama_judge
from evaluation.claim_checker import ClaimChecker
from evaluation.fact_inputs import fact_inputs, question_instruction
from evaluation.judge_validation import evaluate_judge_controls, summarize_validation
from models.judge_controls import maximum_calls
from reporting.judge_comparison import checked_controls, compare_reports, label_counts, main

pytestmark = pytest.mark.unit


@pytest.fixture
def validation():
    catalog = curated_controls()
    planned = iter(catalog.cases)

    def factory(metric, budget):
        case = next(planned)
        client = Mock()
        if metric == "faithfulness":
            client.chat.side_effect = [text_reply(answer) for answer in control_outputs(case)]
            return ClaimChecker(client, TEST_MODEL, max_calls=budget)
        client.structured_chat.side_effect = [chat_response(output) for output in control_outputs(case)]
        return load_ollama_judge()(client, TEST_MODEL, max_calls=budget)

    rows = asyncio.run(evaluate_judge_controls(list(catalog.cases), factory))
    return {
            "catalog_sha256": catalog.sha256,
            "catalog_version": catalog.version,
            "policy_sha256": catalog.policy_sha256,
            "golden_dataset_sha256": catalog.dataset_sha256,
            "maximum_judge_calls": sum(map(maximum_calls, catalog.cases)),
            "judge_model": TEST_MODEL,
            "judge_model_digest": "judge",
            "ragas_version": "0.4.3",
            "faithfulness_model": TEST_MODEL,
            "faithfulness_model_digest": "checker",
            "results": rows,
            **summarize_validation(rows)}


def test_full_control_readback_verifies_all_calls(validation):
    result = checked_controls(validation, curated_controls())
    assert result["status"] == "matched"
    assert [r["citation"]["status"] for r in result["rows"][-3:]] == ["absent", "matched", "unobserved"]
    assert result["labels_by_metric_and_case"]["context_precision/paid_leave"] == {
            "correct": 4,
            "false_accept": 0,
            "false_reject": 0,
            "unresolved": 0}


@pytest.mark.parametrize(("change", "reason"), [(lambda d: d["results"].pop(), "complete bound"),
        (lambda d: d.update(status="mismatch"), "summary changed"),
        (lambda d: d["results"].reverse(), "identical labelled inputs"),
        (lambda d: d["results"][0]["judge_calls"][0]["ollama_response"]["message"].update(content="No"), "raw Yes/No"),
        (lambda d: d["results"][-1]["fact_inputs"]["citation"].update(status="matched"), "attribution"),
        (lambda d: d["results"][0].update(mismatches=["edited"]), "summary differs")])
def test_edited_control_report_is_rejected(validation, change, reason):
    change(validation)
    with pytest.raises(ValueError, match=reason):
        checked_controls(validation, curated_controls())


def test_false_acceptance_and_false_rejection_have_separate_counts():
    counts = label_counts(control("relevant_context_first"), {"verdicts": [0, 1]})
    assert counts == {"correct": 0, "false_accept": 1, "false_reject": 1, "unresolved": 0}
    assert label_counts(control("receipt_condition_supported"), {"response": []})["unresolved"] == 1


def test_cli_saves_verified_report(tmp_path, validation, monkeypatch):
    source = tmp_path / "control.json"
    output = tmp_path / "comparison.json"
    source.write_text(json.dumps(validation))
    monkeypatch.setattr("sys.argv", ["compare", str(source), "--data", str(TEST_DATA), "--output", str(output)])
    assert main() == 0
    comparison = json.loads(output.read_text())
    assert comparison["review"] == []
    assert comparison["human_review"] == "pending"
    assert comparison["runs"][0]["report_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    with pytest.raises(SystemExit):
        main()


def paired_inputs(tmp_path):
    sample = make_paid_leave_sample()
    path = tmp_path / "sample.json"
    path.write_text(json.dumps(sample))
    reports = []
    for model in ("judge-a", "judge-b"):
        report = make_metric_evidence(PAID_LEAVE, path)["correctness"]
        report.update(
                schema_version=2, judge_model=model, judge_model_digest=model + "-digest", ragas_version="0.4.3",
                fact_inputs=fact_inputs(sample))
        report["judge_calls"] = recorded_factual(
                model, sample, report["result"], instruction=question_instruction(sample["user_input"]))
        target = tmp_path / f"{model}.json"
        target.write_text(json.dumps(report))
        reports.append(target)
    return path, reports


def test_pair_must_score_the_same_sample(tmp_path):
    path, reports = paired_inputs(tmp_path)
    result = compare_reports(reports, TEST_DATA, path)
    assert [r["score"] for r in result["runs"]] == [1, 1]
    assert result["sample_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    bad = json.loads(reports[1].read_text())
    bad["sample_sha256"] = "other"
    reports[1].write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="checksum mismatch"):
        compare_reports(reports, TEST_DATA, path)


def test_duplicate_reports_are_not_an_independent_comparison(tmp_path):
    path, reports = paired_inputs(tmp_path)
    with pytest.raises(ValueError, match="Duplicate judge report"):
        compare_reports([reports[0], reports[0]], TEST_DATA, path)
