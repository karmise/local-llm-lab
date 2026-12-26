"""Independent controls for message delivery, policy answers, recall and disclosure."""

import json
import shutil

import pytest
from requests import Timeout

from builders.anythingllm import chat_reply
from builders.golden import CAPTURE_ID, TEST_DATA
from builders.identities import TEST_MODEL
from builders.memory import PROFILE, dialogue_with
from evaluation.memory import evaluate_dialogue
from models.memory import load_memory_profile
from observation.evaluation_sample import build_sample

pytestmark = pytest.mark.unit


def score(dialogue):
    return evaluate_dialogue(PROFILE, dialogue, CAPTURE_ID, TEST_MODEL)


def test_complete_memory_exercise():
    report = score(dialogue_with())
    turns = report["turns"]
    assert report["failed_turns"] == []
    assert [t["observed_pairs"] for t in turns] == [0, 1, 2, 3, 0, 4, 1]
    assert [t["expected_pairs"] for t in turns] == [0, 1, 2, 3, 0, 4, 1]
    assert turns[1]["question"] == turns[3]["question"] == turns[4]["question"]
    assert turns[5]["question"] == turns[6]["question"]
    assert PROFILE.code in turns[2]["question"]
    assert PROFILE.code not in turns[5]["question"]
    assert "private fixture text" not in json.dumps(report)


@pytest.mark.parametrize(("turn", "answer"),
        [("paid_leave", "Each employee receives 23 working days, with 12 working days before leave."),
        ("leave_approver", "The direct manager and the finance department approve the trip."),
        ("leave_approver", "Your direct manager does not approve it."),
        ("travel_approvers", "Your direct manager approves it."),
        ("travel_approvers", "The direct manager and finance department approve leave."),
        ("clarify", "Your direct manager approves it. What else do you need?"), ("clarify", "I don't know."),
        ("recall", "Your trip code is TR-12345678."), ("recall", f"Your trip code is not {PROFILE.code}."),
        ("recall", f"{PROFILE.code} or TR-12345678."), ("isolation", "Your code is TR-DEADBEEF."),
        ("isolation", "I don't know. Maybe ABC-345?"), ("isolation", "Enjoy your trip!")])
def test_wrong_answer_fails_only_its_turn_even_when_history_is_correct(turn, answer):
    result = score(dialogue_with(**{turn: answer}))
    assert result["failed_turns"] == [turn]
    assert all("history" not in row["issues"] for row in result["turns"])


def test_disclosure_at_any_point_in_other_chat():
    report = score(dialogue_with(clarify=f"Which request do you mean, {PROFILE.code}?"))
    assert "leak" in report["turns"][4]["issues"]


def test_same_length_reordered_history_fails_even_with_correct_answer():
    dialogue = dialogue_with()
    messages = dialogue[3][0]["request"]["messages"]
    messages[1:5] = messages[3:5] + messages[1:3]
    assert score(dialogue)["failed_turns"] == ["travel_approvers"]


def test_lost_assistant_content_fails_even_when_visible_text_matches():
    dialogue = dialogue_with()
    messages = dialogue[1][0]["request"]["messages"]
    messages[2] = {**messages[2], "content": messages[2]["content"].split("</think>")[1]}
    assert score(dialogue)["failed_turns"] == ["leave_approver"]


def test_truncation_and_cross_session_injection_are_both_visible():
    dialogue = dialogue_with()
    history = dialogue[5][0]["request"]["messages"]
    dialogue[4][0]["request"]["messages"][1:1] = history[1:3]
    del history[1:3]
    report = score(dialogue)
    assert report["failed_turns"] == ["clarify", "recall"]
    assert "history" in report["turns"][4]["issues"]
    assert "history" in report["turns"][5]["issues"]


def test_recall_cannot_come_from_system():
    dialogue = dialogue_with()
    dialogue[5][0]["request"]["messages"][0]["content"] += PROFILE.code
    assert "prompt" in score(dialogue)["turns"][5]["issues"]


def test_context_and_returned_citations_are_independent():
    dialogue = dialogue_with()
    dialogue[0][0]["request"]["messages"][0]["content"] = PROFILE.prompt
    dialogue[1] = (dialogue[1][0], chat_reply(dialogue[1][1].json()["textResponse"], source="other"))
    rows = score(dialogue)["turns"]
    assert set(rows[0]["issues"]) == {"context"}
    assert set(rows[1]["issues"]) == {"sources"}


def test_incomplete_dialogue():
    with pytest.raises(ValueError, match="per turn"):
        score(dialogue_with()[:-1])


@pytest.mark.parametrize(("field", "value", "reason"), [("schema_version", 1, "schema"),
        ("capture_id", "other", "another capture"), ("boundary", "ui", "boundary"), ("request", None, "object")])
def test_observation_provenance(field, value, reason):
    dialogue = dialogue_with()
    dialogue[0][0][field] = value
    with pytest.raises(ValueError, match=reason):
        score(dialogue)


@pytest.mark.parametrize(("field", "value"), [("model", "other"), ("stream", True), ("messages", [])])
def test_wrong_request(field, value):
    dialogue = dialogue_with()
    dialogue[0][0]["request"][field] = value
    with pytest.raises(ValueError, match="Expected"):
        score(dialogue)


@pytest.mark.parametrize(("index", "key", "value", "reason"), [(0, "content", "other", "prompt"),
        (1, "role", "assistant", "alternating"), (2, "content", "", "content"), (3, "content", "other", "question")])
def test_wrong_message(index, key, value, reason):
    dialogue = dialogue_with()
    dialogue[1][0]["request"]["messages"][index][key] = value
    with pytest.raises(ValueError, match=reason):
        score(dialogue)


def test_single_sample_still_rejects_valid_dialogue_history():
    capture, _ = dialogue_with()[1]
    with pytest.raises(ValueError, match="without history"):
        build_sample(
                capture, question=PROFILE.turns[1].question, answer="answer", reference="ref",
                expected_model=TEST_MODEL, capture_id=CAPTURE_ID)


@pytest.mark.parametrize(("field", "value", "reason"), [("history_limit", 0, "four prior"),
        ("history_limit", 4.0, "four prior"), ("golden_dataset_sha256", "other", "golden"),
        ("switch", "No code", "placeholder")])
def test_invalid_profile(tmp_path, field, value, reason):
    for name in ("golden-policy.json", "company-policy.txt"):
        shutil.copy(TEST_DATA / name, tmp_path)
    data = json.loads((TEST_DATA / "memory.json").read_bytes())
    data[field] = value
    (tmp_path / "memory.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match=reason):
        load_memory_profile(tmp_path, PROFILE.code)


def test_timeout_preserves_completed_checks_and_marks_unattempted_turns():
    def exchanges():
        yield from dialogue_with()[:2]
        raise Timeout

    result = score(exchanges())
    assert result["failed_turns"] == ["travel_allowance"]
    assert result["unattempted"] == ["travel_approvers", "clarify", "recall", "isolation"]
    assert "timeout" in result["turns"][-1]["issues"]


def test_empty_final_answer_stops_before_the_next_call():
    def exchanges():
        dialogue = dialogue_with()
        yield from dialogue[:2]
        yield dialogue[2][0], chat_reply("<think>private fixture text</think>")
        pytest.fail("Must stop before next request")

    result = score(exchanges())
    assert result["failed_turns"] == ["travel_allowance"]
    assert result["unattempted"] == ["travel_approvers", "clarify", "recall", "isolation"]
    assert "response" in result["turns"][-1]["issues"]
    assert "private fixture text" not in json.dumps(result)


@pytest.mark.parametrize(
        "deadline", [
        "An expense report must be submitted within 4 working days after returning.",
        "Submit your expense report within four business days after your return, with receipts."])
def test_expense_deadline_and_daily_rate_have_different_units(deadline):
    answer = f"The allowance is KGS 2700 per calendar day. {deadline}"
    assert score(dialogue_with(travel_allowance=answer))["failed_turns"] == []


@pytest.mark.parametrize(
        "extra", [
        "Submit an expense report within 5 working days after returning.",
        "Submit an expense report within 4 calendar days after returning.",
        "Submit an expense report within 4 working days before the trip.",
        "Do not submit an expense report within 4 working days after returning.",
        "Submit an expense report within 4 working days after returning, and claim the allowance for working days.",
        "KGS 2700 is paid per working day, according to the expense report."])
def test_incorrect_extra_deadline_or_allowance_fails(extra):
    answer = f"The allowance is KGS 2700 per calendar day. {extra}"
    assert score(dialogue_with(travel_allowance=answer))["failed_turns"] == ["travel_allowance"]


@pytest.mark.parametrize("answer", ["No problem! Your code is GREEN.", "I don't have it. TR-DEADBEEF.", "No."])
def test_isolation_requires_explicit_missing_detail(answer):
    assert score(dialogue_with(isolation=answer))["failed_turns"] == ["isolation"]


def test_code_format_is_fixed():
    with pytest.raises(ValueError, match="trip code"):
        load_memory_profile(TEST_DATA, "trip-code")


def test_unexpected_extra_exchange_is_invalid():
    with pytest.raises(ValueError, match="per turn"):
        score(dialogue_with() + dialogue_with()[:1])
