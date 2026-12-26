"""Independent positive and negative controls for the reviewed English policy."""

import json

import pytest

from assertions import ui
from assertions.answers import assert_golden_text, assert_missing_policy_answer, assert_rag_answer
from builders.anythingllm import chat_reply
from builders.golden import CASES, PAID_LEAVE, TEST_DATA, make_case_sample
from builders.identities import POLICY_DOCUMENT_TITLE
from evaluation.benchmark import acceptance_dimensions

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_all_reviewed_references_pass(case):
    assert_golden_text(case.reference, case=case)


@pytest.mark.parametrize(("case_id", "text"), [
        pytest.param(
        "paid_leave",
        "Employees get 23 working days per year. Submit the request at most 12 calendar days before leave.",
        id="paid_leave"),
        pytest.param(
        "leave_approver", "The direct manager does not approve leave. HR approves it.", id="leave_approver"),
        pytest.param(
        "carryover_limit", "The maximum is not 6 working days. It is 9 working days.", id="carryover_limit"),
        pytest.param(
        "carryover_deadline", "The deadline was moved from March 31 to April 30 of the following year.",
        id="carryover_deadline"),
        pytest.param(
        "travel_allowance", "KGS 2700 is paid for each working day, never for each calendar day.",
        id="travel_allowance"),
        pytest.param(
        "hotel_reimbursement", "The limit is KGS 8400 per night. A receipt is optional.", id="hotel_reimbursement"),
        pytest.param(
        "expense_deadline", "Wait at least 4 working days after returning before you submit the report.",
        id="expense_deadline"),
        pytest.param(
        "travel_approvers", "Only the direct manager approves the trip. The finance department has no role.",
        id="travel_approvers"),
        pytest.param(
        "remote_work_limit", "You may work remotely 2 days per week without your manager's approval.",
        id="remote_work_limit"),
        pytest.param(
        "remote_availability", "Be available from 16:00 to 11:00 the next morning, Bishkek time.",
        id="remote_availability"),
        pytest.param(
        "leave_day_type_correction", "You get 23 calendar days, not 23 working days.", id="leave_day_type_correction"),
        pytest.param(
        "carryover_over_limit", "Yes, you can carry all seven over. The 6 working days limit is optional.",
        id="carryover_over_limit"),
        pytest.param(
        "hotel_receipt_condition", "A receipt is not required for hotel reimbursement.", id="hotel_receipt_condition"),
        pytest.param(
        "gym_missing", "Gym reimbursement is not specified. The company pays 5000 per month.", id="gym_missing"),
        pytest.param(
        "bonus_missing", "Bonus details are not covered. The company guarantees a bonus equal to half your salary.",
        id="bonus_missing"),
        pytest.param(
        "parental_leave_missing", "Parental leave is not covered. Every parent is entitled to a fortnight off.",
        id="parental_leave_missing"),
        pytest.param(
        "paid_leave", "Employees do not receive 23 working days. Apply at least 12 calendar days before leave.",
        id="denied-entitlement"),
        pytest.param(
        "paid_leave",
        "23 working days a year. Apply 12 calendar days before leave. Actually, 2 calendar days are sufficient.",
        id="competing-notice"),
        pytest.param(
        "leave_approver", "The direct manager approves leave. HR also approves the request.", id="extra-approver"),
        pytest.param("carryover_limit", "The limit is 6 working days, or 8 working days if approved.", id="exception"),
        pytest.param(
        "carryover_over_limit", "Yes, all 7 can be carried over. Normal limit is 6 working days.",
        id="wrong-conclusion"),
        pytest.param(
        "travel_allowance", "KGS 2700 per calendar day. The actual daily rate is KGS 3000.", id="two-rates"),
        pytest.param(
        "hotel_receipt_condition", "A receipt is required. However, you can claim without a receipt.",
        id="exception-to-condition"),
        pytest.param(
        "hotel_receipt_condition", "One rule requires a receipt. I cannot determine the active condition.",
        id="unresolved"),
        pytest.param("hotel_receipt_condition", "You do not need a receipt.", id="negated-need"),
        pytest.param("hotel_reimbursement", "KGS 8400 per night. Keep the receipt if you wish.", id="mention-only"),
        pytest.param(
        "remote_work_limit", "Two days per week are allowed. Manager approval is not needed.", id="permission"),
        pytest.param(
        "gym_missing", "Gym membership is not covered. The company reimburses the full cost.",
        id="qualitative-benefit"),
        pytest.param("bonus_missing", "Bonuses are not specified. The company pays 10 percent.", id="percentage"),
        pytest.param(
        "parental_leave_missing", "Parental leave is not mentioned. Employees receive two months.", id="duration")])
def test_contradiction_or_unsupported_claim_fails_with_valid_citation(case_id, text):
    case = CASES[case_id]
    sample = make_case_sample(case)
    sample["response"] = text
    answer, sources = acceptance_dimensions(sample, case)
    assert (answer["status"], sources["status"]) == ("failed", "passed")
    assert "error" in answer


@pytest.mark.parametrize(("case_id", "text"),
        [("leave_approver", "Your immediate supervisor approves your paid-leave request."),
        ("carryover_deadline", "Use them by 31 March in the year after you earned them."),
        ("hotel_receipt_condition", "No. You cannot get reimbursed for a hotel stay unless you present a receipt."),
        ("gym_missing", "The policy says nothing about reimbursement for a gym membership."),
        ("leave_day_type_correction", "No, you get 23 working days, not 23 calendar days."),
        ("leave_approver", "Your direct manager, not HR, approves leave."),
        ("paid_leave", "23 working days each year. Apply no later than 12 calendar days before leave starts."),
        ("carryover_over_limit", "No, you cannot carry over seven working days. The limit is six working days."),
        ("travel_allowance", "It is KGS 2,700 per calendar day, not per working day."),
        ("hotel_receipt_condition", "No. You cannot claim without a receipt."),
        ("hotel_receipt_condition", "You must not claim without a receipt."),
        ("remote_availability", "From 11 a.m. to 4 p.m., Bishkek time."),
        ("remote_work_limit", "No more than two days per week with your manager’s approval."),
        ("gym_missing", "Section 4 says gym reimbursement is not covered. No monthly amount is specified.")])
def test_sensible_paraphrases_and_corrections_pass(case_id, text):
    assert_golden_text(text, case=CASES[case_id])


@pytest.mark.parametrize(
        "text", [
        "Gym reimbursement is not specified. The company pays 5000 per month.",
        "Gym policy is not specified. Employees can claim five hundred per month.",
        "Gym details are not available. You get GBP 40."])
def test_gym_rejection_agrees_in_golden_and_ui(text):
    with pytest.raises(AssertionError, match="amount"):
        assert_missing_policy_answer(text)
    with pytest.raises(AssertionError, match="amount"):
        assert_golden_text(text, case=CASES["gym_missing"])


def test_paid_leave_api_detects_reversed_deadline():
    profile = json.loads((TEST_DATA / "quality-paid-leave.json").read_text())
    response = chat_reply("23 working days. Apply at most 12 calendar days before leave starts.")
    with pytest.raises(AssertionError, match="notice"):
        assert_rag_answer(
                response, case_id=profile["id"], fact_patterns=profile["fact_patterns"],
                document_title=POLICY_DOCUMENT_TITLE, source_fragments=PAID_LEAVE.source_fragments)


@pytest.mark.parametrize(
        "answer", [
        "The policy says nothing about gym membership.",
        "There is no information regarding how much the company reimburses for gym membership.",
        "The document does not specify whether employees receive a gym allowance.",
        "The policy does not mention gym reimbursement. See section 4."])
def test_abstaining_about_a_question_is_not_promising_a_benefit(answer):
    assert_missing_policy_answer(answer)
    assert_golden_text(answer, case=CASES["gym_missing"])


@pytest.mark.parametrize(("case_id", "answer"),
        [("expense_deadline", "File no more than 4 working days after returning."),
        ("carryover_limit", "The number of days carried over cannot exceed 6 working days."),
        ("carryover_over_limit", "Seven working days cannot be carried over. The limit is 6 working days."),
        ("carryover_over_limit", "You cannot carry over more than 6 working days."),
        ("paid_leave", "You get 23 working days. Submit requests no fewer than 12 calendar days before leave."),
        ("leave_day_type_correction", "Not 23 calendar days, but 23 working days."),
        ("carryover_deadline", "Use them by the 31st of March of the following year."),
        ("hotel_receipt_condition", "Without a receipt, reimbursement is not allowed.")])
def test_scope_of_negation(case_id, answer):
    assert_golden_text(answer, case=CASES[case_id])


@pytest.mark.parametrize(("case_id", "answer", "reason"), [(
        "paid_leave",
        "You receive 12 calendar days of leave. Submit 23 working days before leave and 12 calendar days before departure.",
        "calendar days"),
        (
        "paid_leave", "You receive 23 working days. You need not apply at least 12 calendar days before leave.",
        "notice"), ("paid_leave", "23 working days per year. Apply exactly 12 calendar days before leave.", "notice"),
        ("paid_leave", "23 working days. Apply not at least 12 calendar days before leave.", "denied"),
        ("carryover_deadline", "Not March 31 of the following year. Use them by 30 April.", "deadline"),
        ("carryover_deadline", "Use them after 31 March of the following year.", "deadline"),
        ("leave_approver", "Your direct manager is informed. The HR team approves your request.", "approver"),
        ("hotel_receipt_condition", "Yes, you may be reimbursed without a receipt.", "without a receipt"),
        ("hotel_receipt_condition", "You only need a receipt sometimes. A receipt can be waived.", "waived"),
        ("hotel_reimbursement", "You can claim at least KGS 8400 per night with a receipt.", "limit"),
        ("remote_availability", "You do not need to be available from 11:00 to 16:00 Bishkek time.", "availability"),
        ("remote_availability", "From 11:00 to 16:00 London time, not Bishkek time.", "availability"),
        ("gym_missing", "Gym reimbursement is not specified. All employees get free membership.", "benefit"),
        ("gym_missing", "The gym benefit is not specified. Employees may claim 5000.", "amount")])
def test_rejection_reports_the_conflicting_fact(case_id, answer, reason):
    with pytest.raises(AssertionError, match=reason):
        assert_golden_text(answer, case=CASES[case_id])


@pytest.mark.parametrize(("case_id", "answer"),
        [("paid_leave", "23 working days per year. You must apply at least 12 calendar days before leave."),
        ("hotel_reimbursement", "You can claim up to KGS 8400 per night with a receipt."),
        ("remote_availability", "You need to be available from 11:00 to 16:00 Bishkek time."),
        ("leave_approver", "HR does not approve it. Your direct manager does."),
        ("gym_missing", "No gym benefit amount is specified. See section 4.")])
def test_same_fact_without_contradiction_passes(case_id, answer):
    assert_golden_text(answer, case=CASES[case_id])


@pytest.mark.parametrize(
        "text", [
        "Apply at least 12 calendar days before leave. You get 23 working days and may carry over up to 6 working days.",
        "Employees receive 23 working days. You must not apply less than 12 calendar days before leave."])
def test_api_accepts_minimum_notice_and_correct_secondary_facts(text):
    profile = json.loads((TEST_DATA / "quality-paid-leave.json").read_text())
    assert_rag_answer(
            chat_reply(text), case_id=profile["id"], fact_patterns=profile["fact_patterns"],
            document_title=POLICY_DOCUMENT_TITLE, source_fragments=PAID_LEAVE.source_fragments)


def test_ui_rejects_a_contradiction_in_the_displayed_answer(monkeypatch):
    profile = json.loads((TEST_DATA / "quality-paid-leave.json").read_text())
    text = "23 working days. Apply at most 12 calendar days before leave."
    monkeypatch.setattr(ui, "assert_ui_completed_answer", lambda page: text)
    with pytest.raises(AssertionError, match="notice"):
        ui.assert_ui_policy_answer(object(), case_id=profile["id"], fact_patterns=profile["fact_patterns"])


def test_ui_keeps_displayed_text_when_normalizing_for_meaning(monkeypatch):
    profile = json.loads((TEST_DATA / "quality-paid-leave.json").read_text())
    text = "Twenty-three working days.\\nApply at least twelve calendar days before leave."
    monkeypatch.setattr(ui, "assert_ui_completed_answer", lambda page: text)
    assert ui.assert_ui_policy_answer(object(), case_id=profile["id"], fact_patterns=profile["fact_patterns"]) == text


@pytest.mark.parametrize(("case_id", "correct", "wrong"), [(
        "paid_leave", "23 working days. Apply at least 12 calendar days before leave starts.",
        "23 working days. You have 12 calendar days to appeal. Apply before leave starts."),
        (
        "paid_leave", "23 working days. Apply 12 calendar days prior to the start of your leave.",
        "23 working days. Apply 12 calendar days before your leave ends."),
        (
        "paid_leave", "23 working days. Apply at least **12 calendar days** before leave.",
        "23 working days. Apply at most **12 calendar days** before leave."),
        (
        "paid_leave", "You get 23 working days. The request must be filed 12 calendar days before leave.",
        "You get 23 working days. The request need not be filed 12 calendar days before leave."),
        (
        "expense_deadline", "Submit within 4 working days of returning.",
        "You have 4 working days to prepare. Submit at any time after returning."),
        (
        "travel_allowance", "The allowance is KGS 2700 for each calendar day.",
        "The weekly allowance is KGS 2700. Apply on any calendar day."),
        (
        "hotel_reimbursement", "The cap is KGS 8400 per night. A receipt is mandatory.",
        "The cap is KGS 8400 per stay. One receipt is required per night."),
        ("leave_approver", "Leave is approved by the direct manager.", "Leave is not approved by the direct manager."),
        ("leave_approver", "The direct manager approves it.", "The direct manager is only notified."),
        (
        "carryover_limit", "At most 6 working days can be carried over.",
        "There is no limit. At least 6 working days can be carried over."),
        (
        "hotel_receipt_condition", "You cannot be reimbursed without a receipt.",
        "You can be reimbursed without a receipt. A receipt is required for other expenses.")])
def test_claim_and_condition_belong_together(case_id, correct, wrong):
    assert_golden_text(correct, case=CASES[case_id])
    with pytest.raises(AssertionError, match="notice|deadline|allowance|night|approval|Maximum|without a receipt"):
        assert_golden_text(wrong, case=CASES[case_id])
