"""Reviewed candidate documents and the version governing the multi-document exercise."""

import hashlib
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from models.golden import GoldenCase, load_golden_dataset
from models.validation import load_catalog, require_object, require_text


@dataclass(frozen=True)
class Document:
    title: str
    company: str
    version: str
    status: str
    effective: date | None
    text: str

    def applies(self, company: str, as_of: date) -> bool:
        return (
                self.company == company and self.status == "approved" and self.effective is not None
                and self.effective <= as_of)


@dataclass(frozen=True)
class SourceProfile:
    version: str
    sha256: str
    dataset_sha256: str
    documents: dict[str, Document]
    active: Document
    as_of: date
    prompt: str
    cases: tuple[GoldenCase, ...]


def _document(row: dict, policy: str) -> Document:
    title, company, version, status = (require_text(row.get(k), k) for k in ("title", "company", "version", "status"))
    if not re.fullmatch(r"[a-z][a-z0-9-]*\.txt", title):
        raise ValueError("Expected a plain document filename")
    if status not in {"approved", "superseded", "proposal", "draft"}:
        raise ValueError(f"Unknown document status for {title}")
    value = row.get("effective")
    effective = None if value is None else date.fromisoformat(require_text(value, "effective date"))
    if (status in {"approved", "superseded"}) != (effective is not None):
        raise ValueError(f"Incorrect effective date for {status}")
    if title == "company-policy.txt":
        if "text" in row or not policy.startswith(f"{company} — fictional company policy, version {version}."):
            raise ValueError("Policy identity differs from reviewed text")
        text = policy
    else:
        body = require_text(row.get("text"), title)
        text = f"{company}. Version {version}. Status: {status}. Effective: {effective or 'not in force'}.\n{body}\n"
    return Document(title, company, version, status, effective, text)


def load_source_profile(root: Path) -> SourceProfile:
    raw = (root / "multidoc.json").read_bytes()
    data = load_catalog(raw, "multi-document profile")
    policy_file = root / "company-policy.txt"
    golden = load_golden_dataset(root / "golden-policy.json", policy_file)
    if data.get("golden_dataset_sha256") != golden.sha256:
        raise ValueError("Multi-document golden dataset checksum mismatch")
    company = require_text(data.get("company"), "company")
    as_of = date.fromisoformat(require_text(data.get("as_of"), "as_of"))
    rows = data.get("documents")
    if not isinstance(rows, list) or len(rows) != 5:
        raise ValueError("Expected five documents")
    policy = policy_file.read_text(encoding="utf-8")
    documents = {}
    for row in rows:
        doc = _document(require_object(row, "document"), policy)
        if doc.title in documents or any(d.version == doc.version and d.company == doc.company
                for d in documents.values()):
            raise ValueError("Duplicate document title or version")
        documents[doc.title] = doc
    active = [doc for doc in documents.values() if doc.applies(company, as_of)]
    if len(active) != 1 or active[0].title != "company-policy.txt" or active[0].version != data.get("active_version"):
        raise ValueError("Expected one governing policy matching the reviewed version and date")
    missing = require_object(data.get("absent"), "absent case")
    if missing.get("id") != "cycling_absent" or any(re.search(r"\b(?:bicycle|cycling|bike)\b", d.text, re.I)
            for d in documents.values()):
        raise ValueError("The absent case must concern a topic outside all documents")
    absent = GoldenCase(
            "cycling_absent", "absent", require_text(missing.get("question"), "question"),
            require_text(missing.get("reference"), "reference"), "No applicable passage exists.", (), (), ())
    prompt = require_text(data.get("prompt"), "prompt").replace("{company}",
            company).replace("{as_of}", as_of.isoformat())
    return SourceProfile(
            require_text(data.get("version"), "version"),
            hashlib.sha256(raw).hexdigest(), golden.sha256, documents, active[0], as_of, prompt,
            (*golden.cases, absent))
