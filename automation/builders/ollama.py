"""Deterministic Ollama HTTP replies for judge adapters under test."""

import json
from typing import Any

from requests import Response

from builders.identities import TEST_MODEL
from helpers.claims import split_claims


def chat_response(
        output: dict[str, Any], *, model: str = TEST_MODEL, done: bool = True, done_reason: str = "stop",
        status_code: int = 200) -> Response:
    """A structured-chat reply whose message content is the JSON-encoded judge output; completed by default."""
    response = Response()
    response.status_code = status_code
    response._content = json.dumps({
            "model": model,
            "done": done,
            "done_reason": done_reason,
            "message": {
            "content": json.dumps(output)}}).encode()
    return response


def text_reply(
        content: str, *, model: str = TEST_MODEL, done: bool = True, done_reason: str = "stop",
        status_code: int = 200) -> Response:
    """A free-form chat reply, such as a claim checker's Yes or No; completed by default."""
    response = Response()
    response.status_code = status_code
    response._content = json.dumps({
            "model": model,
            "done": done,
            "done_reason": done_reason,
            "message": {
            "content": content}}).encode()
    return response


def model_catalog(*models: tuple[str, str], status_code: int = 200) -> Response:
    """An Ollama /api/tags reply listing (name, digest) pairs."""
    response = Response()
    response.status_code = status_code
    response._content = json.dumps({"models": [{"name": name, "digest": digest} for name, digest in models]}).encode()
    return response


def recorded_claims(sample: dict, model: str, verdicts: list[dict] | None = None) -> dict:
    """Build complete raw MiniCheck responses, independently of the production parser."""
    if verdicts is None:
        verdicts = [{"statement": claim, "verdict": 1} for claim in split_claims(sample["response"])]
    document = "\n\n".join(sample["retrieved_contexts"])
    calls = [{
            "claim": v["statement"],
            "prompt": f"Document: {document}\nClaim: {v['statement']}",
            "verdict": v["verdict"],
            "ollama_response": text_reply("Yes" if v["verdict"] else "No", model=model).json()} for v in verdicts]
    return {
            "judge_calls": calls,
            "result": {
            "statements": [v["statement"] for v in verdicts],
            "verdicts": verdicts,
            "value": sum(v["verdict"] for v in verdicts) / len(verdicts)}}


def structured_call(model: str, schema: str, inputs: dict, output: dict, *, instruction: str = "") -> dict:
    return {
            "response_schema": schema,
            "prompt": f"{instruction}\ninput: {json.dumps(inputs)}\nOutput: ",
            "output": output,
            "ollama_response": chat_response(output, model=model).json()}


def recorded_factual(model: str, sample: dict, result: dict, *, instruction: str = "") -> list:
    calls = []
    for side, text, context in (("response", sample["response"], sample["reference"]), ("reference",
            sample["reference"], sample["response"])):
        claims = result[f"{side}_claims"]
        calls.append(
                structured_call(
                model, "ClaimDecompositionOutput", {
                "response": text,
                "coverage": "high",
                "atomicity": "high"}, {"claims": claims}, instruction=instruction))
        calls.append(
                structured_call(
                model, "NLIStatementOutput", {
                "context": context,
                "statements": claims}, {"statements": result[f"{side}_verdicts"]}, instruction=instruction))
    return calls


def recorded_relevance(model: str, sample: dict, result: dict) -> dict:
    common = {"question": sample["user_input"], "answer": sample["reference"]}
    contexts = sample["retrieved_contexts"]
    return {
            "precision_calls": [
            structured_call(model, "ContextPrecisionOutput", {
            **common, "context": context}, v)
            for context, v in zip(contexts, result["precision_verdicts"], strict=True)],
            "recall_calls": [
            structured_call(
            model, "ContextRecallOutput", {
            **common, "context": "\n".join(contexts)}, {"classifications": result["recall_classifications"]})]}
