"""Keep vector-search results, actual model inputs and generated citations independent."""

import re
from dataclasses import dataclass

from assertions.multidoc import assert_source_answer
from helpers.policy_claims import normalize_policy_text
from models.golden import GoldenCase
from models.multidoc import Document, SourceProfile
from models.validation import require_object, require_text


@dataclass(frozen=True)
class Passage:
    document: Document
    text: str


def passage(profile: SourceProfile, text: str, title: str | None = None) -> Passage:
    """Read the SDK header for captured contexts, and cross-check any returned API title."""
    require_text(text, "passage")
    header = re.match(r"\s*<document_metadata>\s*(.*?)</document_metadata>\s*", text, re.S)
    if header:
        names = re.findall(r"^sourceDocument: (.+)$", header[1], re.M)
        if len(names) != 1 or (title is not None and names[0].strip() != title):
            raise ValueError("Inconsistent sourceDocument metadata")
        title = names[0].strip()
        text = text[header.end():]
    if not title or title not in profile.documents:
        raise ValueError(f"Unknown or missing source document: {title}")
    doc = profile.documents[title]
    body = " ".join(require_text(text, "passage body").split())
    if body not in " ".join(doc.text.split()):
        raise ValueError(f"Passage differs from registered version of {title}")
    return Passage(doc, body)


def search_passages(profile: SourceProfile, hits: list) -> list[Passage]:
    if not isinstance(hits, list) or len(hits) > 4:
        raise ValueError("Expected at most four search results")
    passages = []
    for hit in hits:
        metadata = require_object(require_object(hit, "hit").get("metadata"), "hit metadata")
        passages.append(passage(profile, hit.get("text"), require_text(metadata.get("title"), "hit title")))
    return passages


def _describe(passages: list[Passage]) -> list[dict]:
    return [
            dict(
            rank=i, title=p.document.title, version=p.document.version, status=p.document.status,
            company=p.document.company, effective=p.document.effective.isoformat() if p.document.effective else None,
            text=p.text) for i, p in enumerate(passages, 1)]


def _complete_rank(profile: SourceProfile, case: GoldenCase, passages: list[Passage]) -> int | None:
    if not case.source_fragments:
        return None
    missing = set(case.source_fragments)
    for rank, p in enumerate(passages, 1):
        if p.document == profile.active:
            missing = {f for f in missing if f not in p.text}
            if not missing:
                return rank
    return None


def ranking(profile: SourceProfile, case: GoldenCase, passages: list[Passage]) -> dict:
    complete = _complete_rank(profile, case, passages)
    first = next((i for i, p in enumerate(passages, 1) if p.document == profile.active), None)
    earlier = passages[:first - 1] if first else []
    return {
            "passages": _describe(passages),
            "first_active_rank": first,
            "complete_rank": complete,
            "coverage": {
            str(k): complete is not None and complete <= k
            for k in (1, 2, 4)} if case.source_fragments else None,
            "superseded_above_active": any(p.document.status == "superseded" for p in earlier) if first else None,
            "ineligible_above_active": bool(earlier) if first else None}


def compare_search(profile: SourceProfile, case: GoldenCase, hits: list) -> dict:
    """Compare three views of the same top four, without inserting missing hits or using answer labels to sort."""
    passages = search_passages(profile, hits)
    filtered = [
            p for p in passages
            if (p.document.company, p.document.version) == (profile.active.company, profile.active.version)]
    reranked = sorted(passages, key=lambda p: not p.document.applies(profile.active.company, profile.as_of))
    return {
            "case": case.id,
            "category": case.category,
            "question": case.question,
            "required_fragments": list(case.source_fragments),
            "authority": profile.active.title if case.source_fragments else None,
            "version": profile.active.version if case.source_fragments else None,
            "raw": ranking(profile, case, passages),
            "filtered": ranking(profile, case, filtered),
            "reranked": ranking(profile, case, reranked)}


def coverage_summary(rows: list[dict], method: str) -> dict:
    eligible = [row[method]["coverage"] for row in rows if row[method]["coverage"] is not None]
    return {
            "questions": len(eligible),
            "absent": len(rows) - len(eligible),
            "complete_at": {
            str(k): sum(c[str(k)] for c in eligible)
            for k in (1, 2, 4)}}


def _amounts(text: str) -> set[str]:
    """Currency amounts in this corpus. An exact match is evidence of exposure only."""
    normalized = normalize_policy_text(text)
    values = set()
    for match in re.finditer(r"\b(?:(kgs|gbp|usd|eur)\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(kgs|gbp|usd|eur))\b",
            normalized):
        values.add(f"{(match[1] or match[4]).upper()} {match[2] or match[3]}")
    return values


def amount_evidence(answer: str, context: dict, authority: str | None) -> list[dict]:
    observations = []
    for amount in sorted(_amounts(answer)):
        matches = sorted({p["title"] for p in context["passages"] if amount in _amounts(p["text"])})
        origin = "not_observed"
        if matches:
            origin = "governing_document" if authority in matches else "other_documents_only"
        observations.append({"amount": amount, "observed_in": matches, "origin": origin})
    return observations


def source_choice(profile: SourceProfile, case: GoldenCase, search: dict, sample: dict) -> dict:
    """Report each stage even when the previous one failed. Search is a separate API observation."""
    if (case not in profile.cases or sample.get("user_input") != case.question
                or sample.get("reference") != case.reference or search.get("case") != case.id
                or search.get("question") != case.question):
        raise ValueError("Search, case and capture must concern the same reviewed question")
    contexts = sample.get("retrieved_contexts")
    sources = sample.get("response_sources")
    if not isinstance(contexts, list) or not contexts or not isinstance(sources, list):
        raise ValueError("Expected captured contexts and API source list")
    context = ranking(profile, case, [passage(profile, text) for text in contexts])
    returned = ranking(
            profile, case, [
            passage(profile,
            require_object(s, "API source").get("text"), require_text(s.get("title"), "source title"))
            for s in sources])
    answer = require_text(sample.get("response"), "final answer")
    cited = sorted(set(re.findall(r"(?<![\w.-])[\w.-]+\.txt\b", answer, re.I)))
    versions = sorted(set(re.findall(r"\b[A-Z]{2,5}-\d{4}-[A-Z0-9]+\b", answer, re.I)))
    expected = [profile.active.title] if case.source_fragments else []
    amounts = amount_evidence(answer, context, profile.active.title if expected else None)
    issues = {}
    if expected:
        if search["raw"]["complete_rank"] is None:
            issues["search"] = "Required fragments missing from vector search"
        if context["complete_rank"] is None:
            issues["context"] = "Required fragments missing from the actual model input"
        if returned["complete_rank"] is None:
            issues["sources"] = "API did not return supporting passages from the governing version"
    try:
        assert_source_answer(case, answer)
    except AssertionError as error:
        issues["answer"] = str(error).splitlines()[0]
    if case.category in {"missing_information", "absent"} and amounts:
        issues["amounts"] = {a["amount"]: a["origin"] for a in amounts}
    if cited != expected:
        issues["citation"] = f"Expected {expected}, found {cited}"
    if versions and (not expected or versions != [profile.active.version]):
        issues["version"] = f"Unexpected document version in the answer: {versions}"
    return {
            "versions": versions,
            "amount_evidence": amounts,
            "search": search,
            "model_context": context,
            "api_sources": returned,
            "answer": answer,
            "cited": cited,
            "issues": issues,
            "status": "failed" if issues else "passed"}
