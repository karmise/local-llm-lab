"""A shared baseline and four one-factor changes per case and repetition."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from models.golden import GoldenCase
from models.multidoc import Document, load_source_profile
from models.validation import load_catalog, require_object, require_text

FACTORS = ("paraphrase", "language", "order", "model")
SMOKE = ("travel_allowance", "gym_missing")


@dataclass(frozen=True)
class Scenario:
    case: GoldenCase
    paraphrase: str
    russian: str
    documents: tuple[Document, Document]


@dataclass(frozen=True)
class Profile:
    version: str
    sha256: str
    prompt: str
    scenarios: tuple[Scenario, ...]


@dataclass(frozen=True)
class Trial:
    iteration: int
    case: GoldenCase
    variant: str
    model: str
    question: str
    documents: tuple[Document, Document]

    @property
    def key(self) -> str:
        return f"{self.iteration}/{self.case.id}/{self.variant}"


def load_profile(root: Path) -> Profile:
    raw = (root / "robustness.json").read_bytes()
    data = load_catalog(raw, "robustness")
    sources = load_source_profile(root)
    if data.get("multidoc_sha256") != sources.sha256:
        raise ValueError("Review robustness variants against the updated source profile")
    rows = require_object(data.get("cases"), "robustness cases")
    if set(rows) != {case.id for case in sources.cases}:
        raise ValueError("Expected variants for every reviewed source case")
    scenarios = []
    for case in sources.cases:
        row = require_object(rows[case.id], case.id)
        other = sources.documents.get(require_text(row.get("other"), "other document"))
        if not other or other == sources.active:
            raise ValueError(f"{case.id}: expected a registered competing document")
        alternate = require_text(row.get("paraphrase"), "paraphrase")
        russian = require_text(row.get("ru"), "Russian question")
        if " ".join(alternate.lower().split()) == case.question.lower() or re.search("[А-Яа-яЁё]", alternate):
            raise ValueError(f"{case.id}: expected a distinct English paraphrase")
        if not re.search("[А-Яа-яЁё]", russian):
            raise ValueError(f"{case.id}: expected a Russian question")
        scenarios.append(Scenario(case, alternate, russian, (sources.active, other)))
    return Profile(
            require_text(data.get("version"), "version"),
            hashlib.sha256(raw).hexdigest(), require_text(data.get("prompt"), "prompt"), tuple(scenarios))


def plan(profile: Profile, mode: str, models: tuple[str, str], repeat: int) -> list[Trial]:
    if mode not in {"smoke", "full"} or type(repeat) is not int or repeat < 1:
        raise ValueError("Invalid robustness mode or repeat count")
    if len(models) != 2 or models[0] == models[1]:
        raise ValueError("Expected two distinct models")
    trials = []
    for iteration in range(1, repeat + 1):
        for model in models:
            for scenario in profile.scenarios:
                case = scenario.case
                if mode == "smoke" and case.id not in SMOKE:
                    continue
                variants = ("model", ) if model == models[1] else ("baseline", "paraphrase", "language", "order")
                for variant in variants:
                    question = {
                            "paraphrase": scenario.paraphrase,
                            "language": scenario.russian}.get(variant, case.question)
                    documents = scenario.documents[::-1] if variant == "order" else scenario.documents
                    trials.append(Trial(iteration, case, variant, model, question, documents))
    return trials
