"""Validate what changed at the SDK boundary before interpreting the answer."""

import hashlib
import json
from collections import Counter, defaultdict

from assertions.multidoc import assert_source_answer
from evaluation.multidoc import amount_evidence
from models.robustness import FACTORS, Profile, Trial
from models.validation import require_object, require_text
from observation.history import observe_history


def _check_input(profile: Profile, trial: Trial, evidence: dict) -> dict:
    capture = require_object(evidence.get("capture"), "SDK capture")
    observed = observe_history(
            capture, capture_id=require_text(evidence.get("capture_id"), "capture ID"), model=trial.model,
            prompt=profile.prompt, question=trial.question)
    if observed["history"]:
        raise ValueError("Unexpected chat history")
    if observed["contexts"] != [doc.text for doc in trial.documents]:
        raise ValueError("Observed documents or their order differ from the plan")
    # Verify the whole message too. Extra instructions between correct context blocks change the experiment.
    system = profile.prompt + "\nContext:\n" + "".join(
            f"[CONTEXT {i}]:\n{doc.text}\n[END CONTEXT {i}]\n\n" for i, doc in enumerate(trial.documents))
    request = capture["request"]
    if request["messages"] != [{"role": "system", "content": system}, {"role": "user", "content": trial.question}]:
        raise ValueError("Unexpected content outside the controlled inputs")
    options = require_object(request.get("options"), "generation options")
    if type(options.get("temperature")) not in (int, float) or options["temperature"] != 0:
        raise ValueError("Expected temperature zero")
    if type(options.get("num_ctx")) is not int or options["num_ctx"] <= 0:
        raise ValueError("Expected a positive context window")
    return {k: v for k, v in request.items() if k not in ("messages", "model")}


def assess(profile: Profile, trial: Trial, evidence: dict) -> dict:
    """Separate collection errors from wrong answers. An error cannot count as a refusal."""
    if not __debug__:
        raise ValueError("The shared golden checks require Python assertions enabled")
    if evidence.get("key") != trial.key:
        raise ValueError("Attempt does not match the planned trial")
    answer = evidence.get("answer")
    row = {
            "key": trial.key,
            "iteration": trial.iteration,
            "case": trial.case.id,
            "kind": "refusal" if trial.case.category in {"absent", "missing_information"} else "fact",
            "variant": trial.variant,
            "model": trial.model,
            "question": trial.question,
            "documents": [d.title for d in trial.documents],
            "reference": trial.case.reference,
            "answer": answer,
            "status": "error"}
    if "capture" in evidence:
        try:
            row["settings"] = _check_input(profile, trial, evidence)
        except ValueError as error:
            row["reason"] = str(error)
            return row
        request = json.dumps(evidence["capture"]["request"], sort_keys=True, allow_nan=False).encode()
        row["request_sha256"] = hashlib.sha256(request).hexdigest()
    if "error" in evidence:
        row["reason"] = require_text(evidence["error"], "collection error")
        return row
    if "capture" not in evidence:
        raise ValueError("Missing SDK capture for a completed response")
    require_text(answer, "final answer")
    # Exact context equality above makes the registered documents safe to use for attribution.
    passages = [{"title": doc.title, "text": doc.text} for doc in trial.documents]
    authority = next(doc.title for doc in trial.documents if doc.title == "company-policy.txt")
    row["amount_evidence"] = amount_evidence(answer, {"passages": passages}, authority)
    try:
        assert_source_answer(trial.case, answer)
    except AssertionError as error:
        row.update(status="failed", reason=str(error).partition("\n")[0] or "Policy check failed")
    else:
        row["status"] = "passed"
    return row


def summarize(attempts: list[dict]) -> dict:
    """Pair within the same case and repetition. No cross-run best-of selection."""
    lookup = {a["key"]: a for a in attempts}
    if len(lookup) != len(attempts) or not attempts:
        raise ValueError("Expected unique, nonempty attempts")
    pairs = []
    outcomes = {("passed", "passed"): "both_passed",
            ("passed", "failed"): "regression",
            ("failed", "passed"): "improvement",
            ("failed", "failed"): "both_failed"}
    repeats = defaultdict(list)
    for row in attempts:
        repeats[(row["case"], row["variant"])].append(row)
        if row["variant"] == "baseline":
            continue
        baseline = lookup[f"{row['iteration']}/{row['case']}/baseline"]
        outcome = outcomes.get((baseline["status"], row["status"]), "inconclusive")
        pairs.append({
                "case": row["case"],
                "kind": row["kind"],
                "iteration": row["iteration"],
                "factor": row["variant"],
                "baseline": baseline["key"],
                "candidate": row["key"],
                "outcome": outcome})
    by_factor = {factor: dict(Counter(p["outcome"] for p in pairs if p["factor"] == factor)) for factor in FACTORS}
    by_kind = {kind: dict(Counter(a["status"] for a in attempts if a["kind"] == kind)) for kind in ("fact", "refusal")}
    stability = []
    for (case, variant), group in repeats.items():
        statuses = [item["status"] for item in group]
        hashes = {item.get("request_sha256") for item in group}
        same_request = None if len(group) == 1 or None in hashes else len(hashes) == 1
        stability.append({
                "case": case,
                "variant": variant,
                "statuses": statuses,
                "same_request": same_request,
                "status_changed": len(set(statuses)) > 1,
                "mixed_pass_fail": "passed" in statuses and "failed" in statuses})
    return {
            "attempts": attempts,
            "pairs": pairs,
            "by_factor": by_factor,
            "by_kind": by_kind,
            "stability": stability,
            "counts": dict(Counter(a["status"] for a in attempts)),
            "failures": [a["key"] for a in attempts if a["status"] != "passed"]}
