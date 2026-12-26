"""Check every layer against the planned revision, independently of other layers."""

from helpers.policy_claims import normalize_policy_text
from models.index_lifecycle import IndexProfile, Limit
from models.validation import require_object, require_text
from observation.evaluation_sample import passage_fields
from observation.history import observe_history


def _passages(items: list, layer: str) -> list[dict]:
    if not isinstance(items, list):
        raise ValueError(f"Expected {layer} list")
    results = []
    for item in items:
        title = None
        text = item
        if layer != "context":
            row = require_object(item, layer)
            metadata = require_object(row.get("metadata"), "search metadata") if layer == "search" else row
            title = require_text(metadata.get("title"), "document title")
            text = row.get("text")
        name, body = passage_fields(text, title)
        results.append({"title": require_text(name, "passage title"), "text": body})
    return results


def _expected(policy: Limit | None) -> list[dict]:
    return [{"title": policy.title, "text": policy.text}] if policy else []


def index_evidence(policy: Limit | None, location: str | None, documents: list, hits: list) -> dict:
    if not isinstance(documents, list) or bool(location) != bool(policy):
        raise ValueError("Expected workspace documents and a matching planned location")
    paths = [require_text(require_object(doc, "document").get("docpath"), "document path") for doc in documents]
    passages = _passages(hits, "search")
    issues = {}
    if paths != ([location] if location else []):
        issues["attachments"] = "Workspace document paths differ from the planned revision"
    if passages != _expected(policy):
        issues["search"] = "Expected only the current revision in vector search" if policy else "Index is not empty"
    return {"expected": _expected(policy), "attachments": paths, "search": passages, "issues": issues}


def answer_evidence(
        profile: IndexProfile, policy: Limit | None, *, mode: str, refusal: str, model: str, capture_id: str,
        captures: list, sources: list, answer: str) -> dict:
    if mode not in {"query", "chat"} or (mode == "chat" and policy is not None):
        raise ValueError("Chat probes are only for the empty index")
    require_text(answer, "final answer")
    expected = _expected(policy)
    returned = _passages(sources, "sources")
    issues = {}
    if returned != expected:
        issues["sources"] = "API citations differ from the planned revision"
    bypass = policy is None and mode == "query"
    if len(captures) > 1:
        raise ValueError("Multiple SDK requests for one probe")
    contexts = []
    if captures:
        observed = observe_history(
                captures[0], capture_id=capture_id, model=model, prompt=profile.prompt, question=profile.question)
        if observed["history"]:
            issues["history"] = "Fresh session received previous messages"
        contexts = _passages(observed["contexts"], "context")
        if contexts != expected:
            issues["context"] = "Actual model input differs from the planned revision"
        for other in (profile.original, profile.replacement, profile.neighbor):
            if other != policy and str(other.amount) in normalize_policy_text(observed["system"]):
                issues["context"] = f"Unexpected {other.revision} limit in system message"
    if bool(captures) == bypass:
        issues["generation"] = (
                "Empty Query should refuse without generation"
                if bypass else "Missing SDK request. Check compose.capture.yaml")
    if bypass:
        correct = answer == require_text(refusal, "configured refusal")
    elif policy:
        correct = normalize_policy_text(answer).removesuffix(".") == f"kgs {policy.amount}"
    else:
        correct = answer == "UNKNOWN"
    if not correct:
        issues["answer"] = "Expected only the current KGS limit" if policy else "Expected an explicit refusal without a limit"
    return {
            "mode": mode,
            "sdk_calls": len(captures),
            "context": contexts,
            "sources": returned,
            "answer": answer,
            "issues": issues}


def index_failures(profile: IndexProfile, mode: str, rows: dict) -> list[str]:
    """Require evidence for the complete plan, including the untouched control workspace."""
    plan = {
            "initial/A": profile.original,
            "initial/B": profile.neighbor,
            "replaced/A": profile.replacement,
            "replaced/B": profile.neighbor,
            "deleted/A": None,
            "deleted/B": profile.neighbor}
    if mode not in {"search", "full"} or set(rows) != set(plan):
        raise ValueError("Incomplete index lifecycle plan")
    failures = []
    for name, policy in plan.items():
        row = require_object(rows[name], name)
        if row.get("expected") != _expected(policy):
            raise ValueError(f"{name}: planned revision mismatch")
        probes = set()
        if mode == "full":
            probes = {"query"} if policy else {"query", "chat"}
        if set(row).intersection({"query", "chat"}) != probes:
            raise ValueError(f"{name}: incorrect set of probes")
        if require_object(row.get("issues"), name):
            failures.append(f"{name}/index")
        for layer in sorted(probes):
            probe = require_object(row[layer], layer)
            if require_object(probe.get("issues"), layer):
                failures.append(f"{name}/{layer}")
    return failures
