"""Answer and explicit source attribution for the competing-document exercise."""

import re

from assertions.answers import assert_golden_text
from helpers.policy_claims import normalize_policy_text
from models.golden import GoldenCase


def assert_source_answer(case: GoldenCase, answer: str) -> None:
    if case.category != "absent":
        assert_golden_text(answer, case=case)
        return
    text = normalize_policy_text(answer)
    assert re.search(r"\b(?:bike|bicycle|cycling|cyclist)\b", text), "Expected the bicycle commuting topic"
    assert re.search(
            r"\b(?:no (?:relevant |specific )?(?:information|details|mention|policy)|"
            r"not (?:provide|specify|mention|cover|address|specified|mentioned|covered|provided|addressed)|"
            r"insufficient (?:information|evidence)|cannot determine)\b", text), "Expected explicit missing information"
    assert not re.search(
            r"\d|[$€£%]|\b(?:free|half|full cost|not eligible|not reimbursed|"
            r"(?:company|employer|lighthouse) (?:pays|reimburses|covers|does not reimburse)|"
            r"no reimbursement|you (?:get|receive|can claim))\b", text), "Unsupported bicycle benefit or denial"
