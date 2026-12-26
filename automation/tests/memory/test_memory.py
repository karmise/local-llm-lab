"""Observe follow-ups, topic changes and recall across two sessions."""

import pytest

from evaluation.memory import evaluate_dialogue
from observation.evaluation_sample import write_sample

pytestmark = [pytest.mark.memory, pytest.mark.rag]


def test_memory(
        memory_profile, memory_dialogue, capture_id, generation_model, generation_model_digest, automation_root,
        record_property, rag_iteration):
    report = evaluate_dialogue(memory_profile, memory_dialogue, capture_id, generation_model)
    report.update(model_digest=generation_model_digest, rag_iteration=rag_iteration)
    path = automation_root / "reports/memory" / f"{capture_id}.json"
    write_sample(path, report)
    record_property("memory_report", str(path))
    assert not report["failed_turns"], f"{report['failed_turns']} — see {path}"
