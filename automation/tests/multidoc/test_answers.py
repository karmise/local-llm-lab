"""Each selected case uses a separate workspace and exactly one observed model call."""

import pytest

from evaluation.faithfulness import load_sample
from evaluation.multidoc import source_choice

pytestmark = [pytest.mark.multidoc, pytest.mark.rag]


def test_source_choice(
        source_case, source_profile, add_candidates, measure_search, rag_chat, captured_sample_path, save_multidoc,
        generation_model):
    add_candidates()
    search = measure_search(source_case)
    rag_chat(source_case.question, source_case.reference)
    sample, checksum = load_sample(captured_sample_path)
    result = source_choice(source_profile, source_case, search, sample)
    path = save_multidoc(
            source_case.id, {
            "capture_id": sample["capture_id"],
            "sample_sha256": checksum,
            "model": generation_model,
            "model_digest": sample["metadata"]["model_digest"],
            **result})
    assert not result["issues"], f"{result['issues']} — see {path}"
