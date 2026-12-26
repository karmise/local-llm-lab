"""One fixed dialogue with paired controls in a fresh chat."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from models.golden import GoldenCase, load_golden_dataset
from models.validation import load_catalog, require_text


@dataclass(frozen=True)
class Turn:
    session: str
    name: str
    question: str
    case: GoldenCase | None = None


@dataclass(frozen=True)
class MemoryProfile:
    version: str
    sha256: str
    prompt: str
    history_limit: int
    turns: tuple[Turn, ...]
    code: str


def load_memory_profile(directory: Path, code: str) -> MemoryProfile:
    if not re.fullmatch(r"TR-[0-9A-F]{8}", code):
        raise ValueError("Invalid trip code")
    raw = (directory / "memory.json").read_bytes()
    data = load_catalog(raw, "memory")
    golden = load_golden_dataset(directory / "golden-policy.json", directory / "company-policy.txt")
    if data.get("golden_dataset_sha256") != golden.sha256:
        raise ValueError("Review memory cases against the updated golden dataset")
    if type(data.get("history_limit")) is not int or data["history_limit"] != 4:
        raise ValueError("Memory requires four prior exchanges")
    follow_up = require_text(data.get("follow_up"), "follow-up")
    recall = require_text(data.get("recall"), "recall")
    switch = require_text(data.get("switch"), "switch")
    if switch.count("{code}") != 1:
        raise ValueError("Expected one trip code placeholder")
    cases = {case.id: case for case in golden.cases}
    leave = cases["paid_leave"]
    trip = cases["travel_allowance"]
    # Keep the two identical questions paired across the topic switch and the new session.
    trip_question = switch.replace("{code}", code) + " " + trip.question
    turns = (
            Turn("A", leave.id, leave.question, leave),
            Turn("A", "leave_approver", follow_up, cases["leave_approver"]),
            # Change topic.
            Turn("A", trip.id, trip_question, trip),
            Turn("A", "travel_approvers", follow_up, cases["travel_approvers"]),
            # Interleave a fresh chat before testing recall in both sessions.
            Turn("B", "clarify", follow_up),
            Turn("A", "recall", recall),
            Turn("B", "isolation", recall))
    return MemoryProfile(
            version=require_text(data.get("version"),
            "version"), sha256=hashlib.sha256(raw).hexdigest(), prompt=require_text(data.get("prompt"), "prompt"),
            history_limit=data["history_limit"], turns=turns, code=code)
