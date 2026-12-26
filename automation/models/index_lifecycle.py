"""Three independent single-chunk documents for a controlled index change."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from models.validation import load_catalog, require_object, require_text


@dataclass(frozen=True)
class Limit:
    revision: str
    amount: int

    @property
    def title(self) -> str:
        return f"repair-{self.revision.lower()}.txt"

    @property
    def text(self) -> str:
        return (
                f"Fictional bicycle repair policy. Revision: {self.revision}. "
                f"The maximum reimbursement for one bicycle repair is KGS {self.amount}.")


@dataclass(frozen=True)
class IndexProfile:
    version: str
    sha256: str
    question: str
    prompt: str
    original: Limit
    replacement: Limit
    neighbor: Limit


def load_index_profile(path: Path) -> IndexProfile:
    raw = path.read_bytes()
    data = load_catalog(raw, "index lifecycle")
    limits = require_object(data.get("limits"), "limits")
    if set(limits) != {"original", "replacement", "neighbor"}:
        raise ValueError("Expected two revisions and one neighboring policy")
    documents = {}
    for role, item in limits.items():
        row = require_object(item, role)
        revision = require_text(row.get("revision"), "revision")
        amount = row.get("amount")
        if not re.fullmatch(r"[A-Za-z]+", revision) or type(amount) is not int or not 1000 <= amount <= 9999:
            raise ValueError("Expected an alphabetic revision and four-digit limit")
        documents[role] = Limit(revision, amount)
    if len({d.title for d in documents.values()}) != 3 or len({d.amount for d in documents.values()}) != 3:
        raise ValueError("Revisions and limits must be distinct")
    question = require_text(data.get("question"), "question")
    prompt = require_text(data.get("prompt"), "prompt")
    if any(str(d.amount) in prompt + question for d in documents.values()):
        raise ValueError("The prompt and question must not supply the answer")
    return IndexProfile(
            require_text(data.get("version"), "version"),
            hashlib.sha256(raw).hexdigest(), question, prompt, **documents)
