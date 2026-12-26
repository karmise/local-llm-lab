"""Separate policy claims from explicit English source attributions before factual F1."""

import re

from models.validation import require_text

FILE = r"[\w-]+(?:\.[\w-]+)*\.txt\b"
_FILE = re.compile(r"(?<![\w.-])" + FILE, re.I)
_PREFIX = re.compile(
        rf"^(?:according to|based on) (?:the )?(?:provided )?(?:policy (?:in )?|document (?:named )?)?"
        rf"(?:{FILE}|policy|document)(?: \(section \d+\))?\s*[:,]\s*", re.I)
_SUFFIX = re.compile(rf"(?:^|\s+)(?:source(?: document)?\s*:\s*{FILE}|\({FILE}\)|\[{FILE}\])\.?\s*$", re.I)


def source_titles(contexts: list[str]) -> list[str]:
    titles = set()
    for context in contexts:
        header = re.match(r"\s*<document_metadata>\s*(.*?)</document_metadata>", context, re.S)
        if header:
            names = re.findall(r"^sourceDocument: (.+)$", header[1], re.M)
            if len(names) != 1:
                raise ValueError("Expected exactly one policy document in captured context metadata")
            titles.add(names[0].strip())
    return sorted(titles)


def citation_details(sample: dict) -> dict:
    cited = sorted(set(_FILE.findall(sample["response"])))
    titles = source_titles(sample.get("retrieved_contexts", []))
    attribution = "absent" if not cited else "matched" if set(cited) <= set(titles) else "unobserved"
    return {"status": attribution, "cited": cited, "observed": titles}


def fact_inputs(sample: dict) -> dict:
    answer = require_text(sample.get("response"), "answer")
    question = require_text(sample.get("user_input"), "question")
    facts = _SUFFIX.sub("", _PREFIX.sub("", answer.strip())).strip()
    if not facts or not _FILE.sub("", facts).strip(" .,:;-"):
        raise ValueError("No factual answer remains after source attribution")
    return {"method": "policy-facts-v1", "question": question, "facts": facts, "citation": citation_details(sample)}


def question_instruction(question: str) -> str:
    return (
            "\nUse the following question only to resolve references and omitted subjects in the answer and context. "
            "Never extract claims from the question or use its assumptions as evidence. "
            "Preserve negations, conditions and numbers.\nQuestion: " + question)
