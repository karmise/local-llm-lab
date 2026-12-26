"""Build evaluation inputs from observed messages, never from response sources."""

import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from models.validation import require_text


def build_sample(
        capture: dict[str, Any], *, question: str, answer: str, reference: str, expected_model: str,
        capture_id: str) -> dict[str, Any]:
    if capture.get("schema_version") != 2 or capture.get("boundary") != "ollama-sdk-chat":
        raise ValueError("Unsupported observation boundary or schema")
    if capture.get("capture_id") != capture_id:
        raise ValueError("Observation belongs to another capture")
    request = capture["request"]
    messages = request["messages"]
    if request.get("model") != expected_model or request.get("stream") is not False:
        raise ValueError("Expected the selected model and non-streaming chat")
    if len(messages) != 2 or [item.get("role") for item in messages] != ["system", "user"]:
        raise ValueError("Expected one system message and one user message, without history")
    if messages[1].get("content") != question:
        raise ValueError("Observed question does not match the scenario")
    system = messages[0]["content"]
    if "[LLM_TESTKIT_CAPTURE:" in system:
        raise ValueError("The model must receive the prompt without the test capture marker")
    contexts = extract_contexts(system)
    return {
            "schema_version": 1,
            "user_input": question,
            "retrieved_contexts": contexts,
            "response": answer,
            "reference": reference,
            "observation": capture,
            "capture_id": capture_id,
            "context_parser": "anythingllm-1.16.2-ollama"}


def extract_contexts(system: str) -> list[str]:
    # This format belongs to AnythingLLM 1.16.2's Ollama constructPrompt.
    pattern = r"\[CONTEXT (\d+)\]:\n(.*?)\n\[END CONTEXT \1\]"
    matches = list(re.finditer(pattern, system, flags=re.DOTALL))
    remainder = re.sub(pattern, "", system, flags=re.DOTALL)
    if not matches or "[CONTEXT " in remainder or "[END CONTEXT " in remainder:
        raise ValueError("Missing, truncated or unsupported document context boundaries")
    if [int(match[1]) for match in matches] != list(range(len(matches))):
        raise ValueError("Context indices must be contiguous and ordered")
    contexts = [match[2] for match in matches]
    if any(not context.strip() for context in contexts):
        raise ValueError("Empty document context")
    return contexts


def write_sample(path: Path, sample: dict[str, Any]) -> None:
    content = json.dumps(sample, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish complete bytes atomically and exclusively; concurrent readers never see a partial JSON.
    output = NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".evidence-", suffix=".tmp", delete=False)
    temporary = Path(output.name)
    try:
        with output:
            output.write(content)
        os.link(temporary, path)
    finally:
        temporary.unlink()


def passage_fields(text: str, title: str | None = None) -> tuple[str | None, str]:
    """Read the AnythingLLM passage header and cross-check any API title."""
    require_text(text, "passage")
    header = re.match(r"\s*<document_metadata>\s*(.*?)</document_metadata>\s*", text, re.S)
    if header:
        names = re.findall(r"^sourceDocument: (.+)$", header[1], re.M)
        if len(names) != 1 or (title is not None and names[0].strip() != title):
            raise ValueError("Inconsistent sourceDocument metadata")
        title = names[0].strip()
        text = text[header.end():]
    return title, " ".join(require_text(text, "passage body").split())
