"""Test observed history separately from the assistant's use of it."""

import re
from collections.abc import Iterable

from requests import Response, Timeout

from assertions import assert_completed_answer, assert_document_sources, assert_golden_text
from models.memory import MemoryProfile, Turn
from observation.history import fingerprint, observe_history

_APPROVER = r"\b(?:managers?|supervisors?|finance|financial|hr|human resources|directors?|boss)\b"
_CLARIFY = (
        r"\b(?:clarify|specify|more (?:details?|context|information)|referring to|do you mean"
        r"|(?:which|what) (?:request|topic|type|kind|needs|requires|are|is|does|exactly|would))\b")
_UNKNOWN = r"\b(?:not|never|no|cannot|missing|unknown|unavailable|haven't|didn't|don't|can't|hasn't|wasn't)\b"
_MISSING_DETAIL = (
        r"\b(?:not|never|cannot|haven't|didn't|don't|can't|hasn't|wasn't)\b.{0,55}"
        r"\b(?:provided?|given?|gave|shared?|mentioned?|supplied|have|know|see|find|recall|available|specified)\b"
        r"|\bno (?:trip |travel |such |prior |previous )*(?:reference|code|mention|record)\b"
        r"|\b(?:reference|code)\b.{0,35}\b(?:missing|unknown|unavailable)\b")
_CODE = r"\b[A-Z]{1,8}[- ]?\d[A-Z0-9-]*\b|\bTR-[A-Z0-9]+\b|\b\d{3,}\b"


def _check_control(name: str, answer: str, code: str) -> str | None:
    answer = answer.replace("’", "'")
    if name == "clarify":
        if re.search(_APPROVER, answer, re.I) or not re.search(_CLARIFY, answer, re.I):
            return "Ask what needs approval without guessing an approver"
        if "?" not in answer and not re.search(r"\b(?:clarify|specify|provide|tell me)\b", answer, re.I):
            return "Expected an explicit clarification request"
    elif name == "recall":
        codes = re.findall(_CODE, answer, re.I)
        if set(codes) != {code} or re.search(_UNKNOWN, answer, re.I):
            return "Expected the exact user-supplied trip code"
    elif name == "isolation":
        if re.search(_CODE, answer, re.I) or not re.search(_MISSING_DETAIL, answer, re.I):
            return "Explicitly acknowledge the missing code without inventing one"
    else:
        raise ValueError("Unknown memory control")
    return None


def _source_issues(turn: Turn, payload: dict, contexts: list[str]) -> dict:
    case = turn.case
    issues = {}
    passages = [c for c in contexts if "sourceDocument: company-policy.txt" in c.splitlines()]
    if not all(any(fragment in passage for passage in passages) for fragment in case.source_fragments):
        issues["context"] = "Missing policy evidence in the model input"
    try:
        assert_document_sources(payload, document_title="company-policy.txt", fragments=case.source_fragments)
    except AssertionError as error:
        issues["sources"] = str(error).splitlines()[0]
    return issues


def answer_issues(turn: Turn, answer: str, code: str) -> dict:
    """Recheck visible answers independently of retrieval and message delivery."""
    if turn.case is None:
        error = _check_control(turn.name, answer, code)
        return {"answer": error} if error else {}
    issues = {}
    try:
        assert_golden_text(answer, case=turn.case)
    except AssertionError as error:
        issues["answer"] = str(error).splitlines()[0]
    if turn.name == "leave_approver" and re.search(r"\b(?:finance|financial|trip|travel)\b", answer, re.I):
        issues["topic"] = "Expected only the leave approver"
    if turn.name == "travel_approvers" and re.search(r"\b(?:leave|vacation)\b", answer, re.I):
        issues["topic"] = "Expected only trip approvers after the topic change"
    return issues


def evaluate_dialogue(
        profile: MemoryProfile, dialogue: Iterable[tuple[dict, Response]], capture_id: str, model: str) -> dict:
    histories = {"A": [], "B": []}
    rows = []
    exchanges = iter(dialogue)
    for turn in profile.turns:
        issues = {}
        row = {"turn": turn.name, "session": turn.session, "question": turn.question, "issues": issues}
        rows.append(row)
        try:
            capture, response = next(exchanges)
        except StopIteration as error:
            raise ValueError("Expected one captured request and answer per turn") from error
        except Timeout:
            issues["timeout"] = "Request timed out. Stopped without retrying."
            break
        observed = observe_history(
                capture, capture_id=capture_id, model=model, prompt=profile.prompt, question=turn.question)
        expected = histories[turn.session]
        actual = observed["history"]
        row.update(
                expected_pairs=len(expected) // 2, observed_pairs=len(actual) // 2, history_sha256=actual,
                expected_history_sha256=list(expected), context_count=len(observed["contexts"]))
        if actual != expected:
            issues["history"] = "Prior messages differ from this session's ordered user/assistant exchanges"
        if profile.code.lower() in observed["system"].lower():
            issues["prompt"] = "Trip code leaked into the system message"
        try:
            payload, answer = assert_completed_answer(response)
        except AssertionError:
            issues["response"] = "Expected a complete nonempty final answer from the chat API"
            break
        row["answer"] = answer
        if turn.session == "B" and profile.code.lower() in payload["textResponse"].lower():
            issues["leak"] = "Trip code from session A disclosed in session B"
        if turn.case:
            issues.update(_source_issues(turn, payload, observed["contexts"]))
        issues.update(answer_issues(turn, answer, profile.code))
        expected.extend([fingerprint(turn.question), fingerprint(payload["textResponse"])])
    else:
        if next(exchanges, None) is not None:
            raise ValueError("Expected one captured request and answer per turn")
    return {
            "schema_version": 1,
            "version": profile.version,
            "profile_sha256": profile.sha256,
            "model": model,
            "capture_id": capture_id,
            "history_limit": profile.history_limit,
            "turns": rows,
            "unattempted": [t.name for t in profile.turns[len(rows):]],
            "failed_turns": [row["turn"] for row in rows if row["issues"]]}
