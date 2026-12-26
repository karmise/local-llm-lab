"""Faithfulness of one captured sample: each answer sentence checked against the context the model received;
claim verdicts and failure evidence are retained."""

import argparse
import asyncio
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import Settings
from evaluation.claim_checker import CHECKER_MODEL, MAX_CLAIMS, ClaimChecker, claim_prompt, parse_verdict
from evaluation.judge_connection import judge_client
from helpers.claims import split_claims
from helpers.scores import require_score
from observation.evaluation_sample import build_sample, write_sample


def load_sample(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    sample = json.loads(raw)
    # Rebuild from the saved observation to reject edited or unrelated contexts.
    rebuilt = build_sample(
            sample["observation"], question=sample["user_input"], answer=sample["response"],
            reference=sample["reference"], expected_model=sample["observation"]["request"]["model"],
            capture_id=sample["capture_id"])
    if (sample.get("schema_version") != 1 or sample["retrieved_contexts"] != rebuilt["retrieved_contexts"]):
        raise ValueError("Evaluation contexts do not match the saved observation")
    for field in ("user_input", "response", "reference"):
        if not isinstance(sample[field], str) or not sample[field].strip():
            raise ValueError(f"Evaluation sample requires a nonempty {field}")
    return sample, hashlib.sha256(raw).hexdigest()


def validate_result(result: dict[str, Any]) -> dict[str, Any]:
    statements, verdicts = result.get("statements"), result.get("verdicts")
    if (not isinstance(statements, list) or not statements or any(not isinstance(s, str) or not s.strip()
            for s in statements) or not isinstance(verdicts, list)
                or any(not isinstance(v, dict) or not isinstance(v.get("statement"), str) for v in verdicts)
                or Counter(statements) != Counter(item["statement"] for item in verdicts)):
        raise ValueError("Judge verdicts must cover every extracted statement exactly once")
    if any(type(item.get("verdict")) is not int or item["verdict"] not in (0, 1) for item in verdicts):
        raise ValueError("Judge verdict must be 0 or 1")
    require_score(result["value"], "Faithfulness score")
    recomputed = sum(item["verdict"] for item in verdicts) / len(verdicts)
    if not math.isclose(result["value"], recomputed, rel_tol=0, abs_tol=1e-9):
        raise ValueError("Faithfulness score does not match its verdicts")
    return result


def replay_claims(response: str, contexts: list[str], calls: list[dict], model: str) -> dict:
    """Rebuild the ordered statement list and verdicts from the original sample and raw calls."""
    statements = split_claims(response)
    if not isinstance(calls, list) or not 1 <= len(statements) <= MAX_CLAIMS or len(calls) != len(statements):
        raise ValueError("Expected one recorded call per original answer sentence within the claim budget")
    document = "\n\n".join(contexts)
    verdicts = []
    for claim, call in zip(statements, calls, strict=True):
        if not isinstance(call, dict) or call.get("claim") != claim or call.get("prompt") != claim_prompt(document,
                claim):
            raise ValueError("Recorded claim or prompt differs from the original answer and captured context")
        verdict = parse_verdict(call.get("ollama_response"), model)
        if type(call.get("verdict")) is not int or call["verdict"] != verdict:
            raise ValueError("Recorded verdict differs from the raw Yes/No response")
        verdicts.append({"statement": claim, "verdict": verdict})
    return {
            "statements": statements,
            "verdicts": verdicts,
            "value": sum(v["verdict"] for v in verdicts) / len(verdicts)}


def verify_claims(sample: dict, model: str, calls: list[dict], result: dict) -> dict:
    checked = validate_result(result)
    if (not isinstance(calls, list) or any(not isinstance(call, dict) for call in calls)
                or [call.get("claim") for call in calls] != checked["statements"]
                or [call.get("verdict") for call in calls] != [v["verdict"] for v in checked["verdicts"]]):
        raise ValueError("Faithfulness summary differs from raw judge calls")
    replayed = replay_claims(sample["response"], sample["retrieved_contexts"], calls, model)
    if any(checked[field] != value for field, value in replayed.items()):
        raise ValueError("Faithfulness summary differs from the replayed answer")
    return replayed


async def score_sample(sample: dict[str, Any], checker: ClaimChecker) -> dict[str, Any]:
    """The share of answer sentences that the checker finds supported by the captured contexts."""
    statements = split_claims(sample["response"])
    if not statements:
        raise ValueError("The answer contains no sentence to check")
    if len(statements) > checker.max_calls:
        raise ValueError(f"The answer has {len(statements)} sentences; the claim budget is {checker.max_calls}")
    document = "\n\n".join(sample["retrieved_contexts"])
    verdicts = [{"statement": claim, "verdict": checker.check(document, claim)} for claim in statements]
    return validate_result({
            "value": sum(item["verdict"] for item in verdicts) / len(verdicts),
            "statements": statements,
            "verdicts": verdicts})


def evaluate_sample_report(sample_path: Path, *, settings: Settings, judge_model: str = CHECKER_MODEL) -> dict[str,
        Any]:
    """Check every answer sentence once and preserve completed or failed evidence."""
    report: dict[str, Any] = {
            "schema_version": 2,
            "metric": "faithfulness",
            "method": "sentence split in code; one grounding check per sentence",
            "status": "error",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "sample_path": str(sample_path.resolve()),
            "judge_model": judge_model,
            "threshold": None,
            "interpretation": "Exploratory judge result; not a calibrated quality gate"}
    checker = None
    try:
        sample, checksum = load_sample(sample_path)
        report["sample_sha256"] = checksum
        report["generation_model"] = sample["observation"]["request"]["model"]
        report["same_generation_and_judge_model"] = report["generation_model"] == judge_model
        with judge_client(settings, judge_model) as (client, report["judge_model_digest"]):
            checker = ClaimChecker(client, judge_model, settings.llm_timeout)
            report["judge_configuration"] = {"options": checker.options, "retries": 0}
            report["result"] = asyncio.run(score_sample(sample, checker))
        report["status"] = "completed"
    except Exception as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)}
    finally:
        if checker:
            report["judge_calls"] = checker.calls
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--judge-model", default=CHECKER_MODEL)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new file")
    report = evaluate_sample_report(args.sample, settings=Settings.from_env(), judge_model=args.judge_model)
    write_sample(args.output, report)
    if report["status"] != "completed":
        print(f"Evaluation failed; details saved to {args.output}")
        return 1
    print(f"Faithfulness: {report['result']['value']:.3f}; details saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
