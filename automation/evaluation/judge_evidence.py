"""Check recorded RAGAS 0.4.3 requests and structured replies without importing a model."""

import json

from evaluation.fact_inputs import question_instruction
from models.validation import require_object, require_text


def _verify(call: dict, model: str, schema: str, expected: dict, instruction: str = "") -> None:
    require_text(model, "judge model")
    payload = require_object(call.get("ollama_response"), "raw judge response")
    if payload.get("model") != model or payload.get("done") is not True or payload.get("done_reason") != "stop":
        raise ValueError("Structured judge returned a different model or incomplete response")
    content = require_object(payload.get("message"), "judge message").get("content")
    output = json.loads(require_text(content, "judge JSON"))
    # Preserve the difference between boolean and integer labels.
    if json.dumps(output, sort_keys=True) != json.dumps(call.get("output"), sort_keys=True):
        raise ValueError("Raw structured judge response differs from recorded output")
    prompt = require_text(call.get("prompt"), "recorded judge prompt")
    prefix, sep, body = prompt.rpartition("\ninput: ")
    if not sep or instruction not in prefix or call.get("response_schema") != schema:
        raise ValueError("Unexpected judge prompt or response schema")
    data, offset = json.JSONDecoder().raw_decode(body)
    if data != expected or not body[offset:].startswith("\nOutput:"):
        raise ValueError("Judge prompt inputs differ from the captured sample")


def verify_factual_calls(calls: list[dict], model: str, response: str, reference: str, question: str | None) -> None:
    instruction = question_instruction(question) if question else ""
    if len(calls) != 4:
        raise ValueError("Expected two decompositions and two claim verifications")
    for i, text, context in ((0, response, reference), (2, reference, response)):
        _verify(
                calls[i], model, "ClaimDecompositionOutput", {
                "response": text,
                "atomicity": "high",
                "coverage": "high"}, instruction)
        _verify(
                calls[i + 1], model, "NLIStatementOutput", {
                "context": context,
                "statements": calls[i]["output"]["claims"]}, instruction)


def verify_context_calls(calls: list[dict], model: str, sample: dict, *, recall: bool) -> None:
    contexts = sample["retrieved_contexts"]
    passages = ["\n".join(contexts)] if recall else contexts
    for call, context in zip(calls, passages, strict=True):
        _verify(
                call, model, "ContextRecallOutput" if recall else "ContextPrecisionOutput", {
                "question": sample["user_input"],
                "answer": sample["reference"],
                "context": context})
