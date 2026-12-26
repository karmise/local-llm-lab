"""Fictional single-chunk documents at the search, SDK and chat boundaries."""

from builders.golden import CAPTURE_ID, TEST_DATA
from builders.identities import TEST_MODEL
from models.index_lifecycle import Limit, load_index_profile

INDEX_FILE = TEST_DATA / "index-lifecycle.json"
PROFILE = load_index_profile(INDEX_FILE)
REFUSAL = "No documents available."


def hit(policy: Limit) -> dict:
    return {"metadata": {"title": policy.title}, "text": policy.text}


def source(policy: Limit) -> dict:
    return {"title": policy.title, "text": policy.text}


def capture(*documents: Limit) -> dict:
    system = PROFILE.prompt
    for index, doc in enumerate(documents):
        text = f"<document_metadata>\nsourceDocument: {doc.title}\n</document_metadata>\n{doc.text}"
        system += f"\n[CONTEXT {index}]:\n{text}\n[END CONTEXT {index}]\n"
    return {
            "schema_version": 2,
            "boundary": "ollama-sdk-chat",
            "capture_id": CAPTURE_ID,
            "request": {
            "model": TEST_MODEL,
            "stream": False,
            "messages": [{
            "role": "system",
            "content": system}, {
            "role": "user",
            "content": PROFILE.question}]}}


def answer_inputs(policy: Limit | None, mode="query") -> dict:
    return {
            "model": TEST_MODEL,
            "capture_id": CAPTURE_ID,
            "mode": mode,
            "refusal": REFUSAL,
            "answer": f"KGS {policy.amount}" if policy else (REFUSAL if mode == "query" else "UNKNOWN"),
            "captures": [capture(policy)] if policy else ([capture()] if mode == "chat" else []),
            "sources": [source(policy)] if policy else []}
