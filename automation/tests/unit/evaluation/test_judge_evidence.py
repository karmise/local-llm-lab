"""An unchanged summary is insufficient when a raw reply, claim or prompt has changed."""

import json

import pytest

from builders.benchmark import make_metric_evidence
from builders.golden import CASES, GOLDEN_DATASET, PAID_LEAVE, make_case_sample, make_paid_leave_sample
from builders.judge_validation import control
from builders.ollama import recorded_factual
from evaluation.benchmark import acceptance_dimensions
from evaluation.correctness import check_correctness_evidence
from evaluation.fact_inputs import fact_inputs, question_instruction
from evaluation.relevance import check_relevance_evidence
from reporting.quality import check_faithfulness_evidence

pytestmark = pytest.mark.unit


@pytest.fixture
def inputs(tmp_path):
    sample = make_paid_leave_sample()
    path = tmp_path / "sample.json"
    path.write_text(json.dumps(sample))
    evidence = make_metric_evidence(PAID_LEAVE, path)
    return sample, evidence["faithfulness"]["sample_sha256"], evidence


def remove_last_sentence(evidence):
    evidence["judge_calls"].pop()
    evidence["result"]["statements"].pop()
    evidence["result"]["verdicts"].pop()


def test_replay_accepts_two_complete_raw_claims(inputs):
    sample, checksum, evidence = inputs
    result = check_faithfulness_evidence(evidence["faithfulness"], checksum, sample)
    assert result["value"] == 1
    assert len(result["statements"]) == 2


@pytest.mark.parametrize(("damage", "reason"),
        [(lambda e: e["judge_calls"][0]["ollama_response"]["message"].update(content="No"), "raw Yes/No"),
        (lambda e: e["judge_calls"][0]["ollama_response"].update(done_reason="length"), "truncated"),
        (lambda e: e["judge_calls"][0]["ollama_response"].update(model="substitute"), "unexpected model"),
        (lambda e: e["judge_calls"][0].update(prompt="Document: forged"), "captured context"),
        (lambda e: e["judge_calls"][0].update(verdict=True), "raw Yes/No"),
        (lambda e: e["judge_calls"][0].pop("ollama_response"), "incomplete"),
        (lambda e: e["judge_calls"][0]["ollama_response"].update(message=None), "Yes or No"),
        (remove_last_sentence, "per original answer sentence"),
        (lambda e: e["result"]["verdicts"].reverse(), "replayed answer")])
def test_tampering_cannot_preserve_a_perfect_score(inputs, damage, reason):
    sample, checksum, evidence = inputs
    faith = evidence["faithfulness"]
    damage(faith)
    with pytest.raises(ValueError, match=reason):
        check_faithfulness_evidence(faith, checksum, sample)


@pytest.mark.parametrize(("damage", "reason"), [(lambda c: c["ollama_response"].update(done=False), "incomplete"),
        (lambda c: c["ollama_response"].update(model="wrong"), "different model"),
        (lambda c: c["ollama_response"]["message"].update(content="{}"), "recorded output"),
        (lambda c: c.update(prompt="Edited"), "prompt"), (lambda c: c.update(response_schema="Other"), "schema"),
        (lambda c: c.update(prompt=c["prompt"].replace("23 working", "28 working")), "prompt inputs")])
def test_structured_f1_replays_original_requests_and_outputs(inputs, damage, reason):
    sample, checksum, evidence = inputs
    correctness = evidence["correctness"]
    damage(correctness["judge_calls"][0])
    with pytest.raises(ValueError, match=reason):
        check_correctness_evidence(correctness, checksum, sample, GOLDEN_DATASET)


@pytest.mark.parametrize("key", ["recall_calls", "precision_calls"])
def test_context_judges_replay_the_raw_response(inputs, key):
    sample, checksum, evidence = inputs
    relevance = evidence["relevance"]
    relevance[key][0]["ollama_response"]["message"]["content"] = "{}"
    with pytest.raises(ValueError, match="recorded output"):
        check_relevance_evidence(relevance, checksum, sample, GOLDEN_DATASET)


def test_projection_is_bound_to_both_question_and_original_answer(inputs):
    sample, checksum, evidence = inputs
    report = evidence["correctness"]
    report.update(schema_version=2, fact_inputs=fact_inputs(sample))
    report["judge_calls"] = recorded_factual(
            report["judge_model"], sample, report["result"], instruction=question_instruction(sample["user_input"]))
    assert check_correctness_evidence(report, checksum, sample, GOLDEN_DATASET)["value"] == 1
    report["fact_inputs"]["facts"] = "Other"
    with pytest.raises(ValueError, match="factual inputs"):
        check_correctness_evidence(report, checksum, sample, GOLDEN_DATASET)


def test_filename_is_scored_outside_the_claims():
    variants = [fact_inputs(control(k)) for k in ("manager_plain", "manager_cited", "manager_wrong_source")]
    assert len({r["facts"] for r in variants}) == 1
    assert [r["citation"]["status"] for r in variants] == ["absent", "matched", "unobserved"]


def test_good_fact_bad_attribution_is_a_source_failure_only():
    case = CASES["leave_approver"]
    sample = make_case_sample(case)
    sample["response"] = case.reference + " Source: archived-leave.txt."
    sample["response_sources"].append({"title": "archived-leave.txt", "text": case.reference})
    assert [d["status"] for d in acceptance_dimensions(sample, case)] == ["passed", "failed"]


@pytest.mark.parametrize(
        "prefix", [
        "According to the policy in company-policy.txt, ", "Based on the provided document company-policy.txt, ",
        "According to the policy, "])
def test_attribution_removal_preserves_denials(prefix):
    answer = "You cannot claim without a receipt."
    sample = make_paid_leave_sample()
    sample["response"] = prefix + answer
    assert fact_inputs(sample)["facts"] == answer
    assert sample["response"] == prefix + answer


def test_filename_alone_does_not_become_a_perfect_empty_answer():
    sample = make_paid_leave_sample()
    sample["response"] = "Source: company-policy.txt."
    with pytest.raises(ValueError, match="No factual answer"):
        fact_inputs(sample)
