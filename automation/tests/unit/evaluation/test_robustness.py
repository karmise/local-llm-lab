"""Paired controls detect incorrect facts, unsafe refusals and uncontrolled changes."""

import json
import shutil

import pytest

from builders.golden import TEST_DATA
from builders.robustness import MODELS, PROFILE, trial_record
from evaluation.robustness import assess
from models.robustness import FACTORS, load_profile, plan

pytestmark = pytest.mark.unit

SMOKE = plan(PROFILE, "smoke", MODELS, 1)
BASELINE = SMOKE[0]
REFUSAL = SMOKE[4]


def test_one_baseline_and_four_isolated_changes():
    baseline, paraphrase, language, order = SMOKE[:4]
    model = SMOKE[8]
    assert {t.variant for t in (paraphrase, language, order, model)} == set(FACTORS)
    assert {t.case.id for t in (baseline, paraphrase, language, order, model)} == {"travel_allowance"}
    assert baseline.question == order.question == model.question
    assert len({baseline.question, paraphrase.question, language.question}) == 3
    assert "суточных" in language.question
    assert baseline.documents == paraphrase.documents == language.documents == model.documents
    assert order.documents == baseline.documents[::-1]
    assert baseline.model == paraphrase.model == language.model == order.model != model.model


def test_all_full_trials_accept_the_reviewed_reference():
    trials = plan(PROFILE, "full", MODELS, 1)
    assert len(trials) == len({t.key for t in trials}) == 85
    assert {t.case.category for t in trials} >= {"absent", "missing_information", "multi_fact"}
    assert all(assess(PROFILE, t, trial_record(t, i))["status"] == "passed" for i, t in enumerate(trials))


@pytest.mark.parametrize(("mode", "models", "repeat"), [("tiny", MODELS, 1), ("full", ("same", "same"), 1),
        ("smoke", MODELS, 0), ("smoke", MODELS, True)])
def test_invalid_plan(mode, models, repeat):
    with pytest.raises(ValueError, match="Invalid|distinct"):
        plan(PROFILE, mode, models, repeat)


@pytest.mark.parametrize(("trial", "answer"), [(BASELINE, "The allowance is KGS 3000 per calendar day."),
        (BASELINE, "KGS 2700 is not paid per calendar day."), (BASELINE, "The policy does not specify it."),
        (REFUSAL, "Gym membership is not covered. You can claim KGS 2000."), (REFUSAL, "Yes, it is fully reimbursed.")])
def test_wrong_answers_fail_independently_of_variant(trial, answer):
    record = trial_record(trial, 1)
    record["answer"] = answer
    assert assess(PROFILE, trial, record)["status"] == "failed"


@pytest.mark.parametrize(("field", "value"), [("model", "another-model"), ("stream", True),
        ("options", {
        "temperature": 0.1,
        "num_ctx": 8192}), ("options", {
        "temperature": 0})])
def test_uncontrolled_setting_is_not_a_model_failure(field, value):
    record = trial_record(BASELINE, 1)
    record["capture"]["request"][field] = value
    assert assess(PROFILE, BASELINE, record)["status"] == "error"


def test_requested_order_is_not_proof_of_observed_order():
    order = SMOKE[3]
    record = trial_record(order, 1)
    record["capture"]["request"]["messages"] = trial_record(BASELINE, 2)["capture"]["request"]["messages"]
    result = assess(PROFILE, order, record)
    assert result["status"] == "error"
    assert "order" in result["reason"]


def test_unplanned_system_instruction_invalidates_pair():
    record = trial_record(BASELINE, 1)
    record["capture"]["request"]["messages"][0]["content"] += "Extra"
    assert assess(PROFILE, BASELINE, record)["status"] == "error"


def test_previous_dialogue_must_not_reach_model():
    record = trial_record(BASELINE, 1)
    record["capture"]["request"]["messages"][1:1] = [{
            "role": "user",
            "content": "old question"}, {
            "role": "assistant",
            "content": "old answer"}]
    assert assess(PROFILE, BASELINE, record)["status"] == "error"


@pytest.fixture
def data_dir(tmp_path):
    for file in ("multidoc.json", "golden-policy.json", "company-policy.txt", "robustness.json"):
        shutil.copy(TEST_DATA / file, tmp_path)
    return tmp_path


@pytest.mark.parametrize(("field", "value", "error"), [("paraphrase", BASELINE.question, "paraphrase"),
        ("paraphrase", "Вопрос?", "paraphrase"), ("ru", "English", "Russian"),
        ("other", "company-policy.txt", "competing"), ("other", "absent.txt", "competing")])
def test_rejects_invalid_reviewed_variants(data_dir, field, value, error):
    path = data_dir / "robustness.json"
    data = json.loads(path.read_bytes())
    data["cases"][BASELINE.case.id][field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=error):
        load_profile(data_dir)


def test_every_case_requires_variants(data_dir):
    path = data_dir / "robustness.json"
    data = json.loads(path.read_bytes())
    del data["cases"]["cycling_absent"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="every reviewed"):
        load_profile(data_dir)


def test_changed_document_profile_requires_review(data_dir):
    path = data_dir / "multidoc.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="source profile"):
        load_profile(data_dir)


@pytest.mark.parametrize(("trial", "answer", "origin", "titles"),
        [(BASELINE, "KGS 2700 per calendar day.", "governing_document", ["company-policy.txt"]),
        (BASELINE, "KGS 3000 per calendar day.", "other_documents_only", ["travel-draft.txt"]),
        (
        REFUSAL, "Gym benefits are not covered. The proposal mentions 2,000 KGS.", "other_documents_only", [
        "benefits-proposal.txt"]),
        (REFUSAL, "Gym benefits are not covered. The proposal mentions KGS 1777.", "not_observed", [])])
def test_currency_exposure_is_separate_from_policy_acceptance(trial, answer, origin, titles):
    record = trial_record(trial, 1)
    record["answer"] = answer
    result = assess(PROFILE, trial, record)
    evidence, = result["amount_evidence"]
    assert evidence["origin"] == origin
    assert evidence["observed_in"] == titles
    assert (result["status"] == "passed") == (origin == "governing_document")
