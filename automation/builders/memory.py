"""A complete pair of fictional chats with the exact SDK inputs for each call."""

from builders.anythingllm import chat_reply
from builders.golden import CAPTURE_ID, TEST_DATA, policy_context
from builders.identities import TEST_MODEL
from models.memory import load_memory_profile

PROFILE = load_memory_profile(TEST_DATA, "TR-A10F00B5")


def dialogue_with(**overrides):
    controls = {
            "clarify": "Which request do you mean?",
            "recall": f"Your trip code is {PROFILE.code}.",
            "isolation": "You haven't provided a trip reference code in this chat."}
    histories = {"A": [], "B": []}
    system = PROFILE.prompt + "\nContext:\n[CONTEXT 0]:\n" + policy_context() + "\n[END CONTEXT 0]\n\n"
    dialogue = []
    for turn in PROFILE.turns:
        history = histories[turn.session]
        user = {"role": "user", "content": turn.question}
        messages = [{"role": "system", "content": system}, *history, user]
        capture = {
                "schema_version": 2,
                "boundary": "ollama-sdk-chat",
                "capture_id": CAPTURE_ID,
                "request": {
                "model": TEST_MODEL,
                "stream": False,
                "messages": messages}}
        answer = turn.case.reference if turn.case else controls[turn.name]
        raw = "<think>private fixture text</think>" + overrides.get(turn.name, answer)
        dialogue.append((capture, chat_reply(raw, document="company-policy.txt")))
        history.extend([user, {"role": "assistant", "content": raw}])
    return dialogue
