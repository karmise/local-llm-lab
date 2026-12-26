"""Parse the separate, non-streaming AnythingLLM chat history boundary."""

from hashlib import sha256

from models.validation import require_object, require_text
from observation.evaluation_sample import extract_contexts


def fingerprint(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def observe_history(capture: dict, *, capture_id: str, model: str, prompt: str, question: str) -> dict:
    require_object(capture, "capture")
    if capture.get("schema_version") != 2 or capture.get("boundary") != "ollama-sdk-chat":
        raise ValueError("Unsupported observation boundary or schema")
    if capture.get("capture_id") != capture_id:
        raise ValueError("Observation belongs to another capture")
    request = require_object(capture.get("request"), "request")
    if request.get("model") != model or request.get("stream") is not False:
        raise ValueError("Expected the selected model and non-streaming chat")
    messages = request.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError("Expected system, optional history and user messages")
    roles = [require_object(m, "message").get("role") for m in messages]
    if roles != ["system", *(["user", "assistant"] * ((len(messages) - 2) // 2)), "user"]:
        raise ValueError("Expected alternating user/assistant history")
    content = [require_text(m.get("content"), "message content") for m in messages]
    if content[-1] != question:
        raise ValueError("Observed question does not match the scenario")
    system = content[0]
    if "[LLM_TESTKIT_CAPTURE:" in system or not system.startswith(prompt):
        raise ValueError("Unexpected memory prompt or capture marker")
    suffix = system[len(prompt):].strip()
    contexts = extract_contexts(suffix) if suffix else []
    # Preserve exact comparisons (including any reasoning markup) without copying private text into reports.
    return {"history": [fingerprint(text) for text in content[1:-1]], "contexts": contexts, "system": system}
