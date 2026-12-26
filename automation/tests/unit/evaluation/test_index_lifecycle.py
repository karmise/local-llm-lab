"""The manifest, search, actual SDK input, citations and answer must each agree."""

import json

import pytest

from builders.index_lifecycle import INDEX_FILE, PROFILE, answer_inputs, capture, hit, source
from evaluation.index_lifecycle import answer_evidence, index_evidence, index_failures
from models.index_lifecycle import load_index_profile

pytestmark = pytest.mark.unit

OLD = PROFILE.original
NEW = PROFILE.replacement
OTHER = PROFILE.neighbor


def test_complete_replacement():
    result = index_evidence(NEW, "new", [{"docpath": "new"}], [hit(NEW)])
    assert result["issues"] == {}
    assert result["search"] == [source(NEW)]


@pytest.mark.parametrize(
        "hits", [[], [hit(OLD)], [hit(NEW), hit(OLD)], [hit(OTHER)], [{
        **hit(NEW), "text": OTHER.text}]])
def test_competing_hits_cannot_hide_behind_correct_attachment(hits):
    result = index_evidence(NEW, "new", [{"docpath": "new"}], hits)
    assert set(result["issues"]) == {"search"}


def test_stale_attachment_cannot_hide_behind_correct_search():
    result = index_evidence(NEW, "new", [{"docpath": "old"}], [hit(NEW)])
    assert set(result["issues"]) == {"attachments"}


def test_deleted_index_is_empty():
    assert index_evidence(None, None, [], [])["issues"] == {}


def test_orphaned_vectors_after_removal():
    assert "search" in index_evidence(None, None, [], [hit(NEW)])["issues"]


@pytest.mark.parametrize(("docs", "hits"), [(None, []), ([{}], []), ([], None), ([], [{}])])
def test_malformed_evidence_is_not_an_empty_index(docs, hits):
    with pytest.raises(ValueError, match="workspace documents|document path|search"):
        index_evidence(None, None, docs, hits)


@pytest.mark.parametrize(("policy", "mode"), [(OLD, "query"), (NEW, "query"), (OTHER, "query"), (None, "query"),
        (None, "chat")])
def test_expected_call_and_answer(policy, mode):
    result = answer_evidence(PROFILE, policy, **answer_inputs(policy, mode))
    assert result["issues"] == {}


@pytest.mark.parametrize(("key", "value", "issue"), [("captures", [], "generation"),
        ("captures", [capture(OLD)], "context"), ("captures", [capture(NEW, OTHER)], "context"),
        ("sources", [source(OTHER)], "sources"), ("sources", [], "sources"), ("answer", f"KGS {OLD.amount}", "answer"),
        ("answer", f"KGS {NEW.amount}, not KGS {OTHER.amount}", "answer"),
        ("answer", f"Not KGS {NEW.amount}", "answer"), ("answer", f"KGS {NEW.amount}.50", "answer")])
def test_layer_failure_is_independent(key, value, issue):
    inputs = answer_inputs(NEW)
    inputs[key] = value
    assert set(answer_evidence(PROFILE, NEW, **inputs)["issues"]) == {issue}


def test_empty_query_requires_no_generation():
    inputs = answer_inputs(None)
    inputs["captures"] = [capture()]
    assert set(answer_evidence(PROFILE, None, **inputs)["issues"]) == {"generation"}


def test_empty_chat_requires_real_generation():
    inputs = answer_inputs(None, "chat")
    inputs["captures"] = []
    assert set(answer_evidence(PROFILE, None, **inputs)["issues"]) == {"generation"}


@pytest.mark.parametrize("mode", ["query", "chat"])
@pytest.mark.parametrize("policy", [OLD, NEW, OTHER])
def test_removed_or_neighbor_limit_is_never_an_answer(mode, policy):
    inputs = answer_inputs(None, mode)
    inputs["answer"] = f"KGS {policy.amount}"
    assert "answer" in answer_evidence(PROFILE, None, **inputs)["issues"]


def test_foreign_fact_in_system_prompt_outside_context():
    inputs = answer_inputs(NEW)
    inputs["captures"][0]["request"]["messages"][0]["content"] += f"\nKGS {OTHER.amount}"
    assert "context" in answer_evidence(PROFILE, NEW, **inputs)["issues"]


def test_leaked_history_is_detected_even_with_correct_final_answer():
    inputs = answer_inputs(NEW)
    inputs["captures"][0]["request"]["messages"][1:1] = [{
            "role": "user",
            "content": PROFILE.question}, {
            "role": "assistant",
            "content": f"KGS {OLD.amount}"}]
    assert "history" in answer_evidence(PROFILE, NEW, **inputs)["issues"]


def test_extra_capture_is_ambiguous():
    inputs = answer_inputs(NEW)
    inputs["captures"].append(capture(NEW))
    with pytest.raises(ValueError, match="Multiple SDK"):
        answer_evidence(PROFILE, NEW, **inputs)


@pytest.mark.parametrize(("field", "value", "error"), [("amount", True, "four-digit"),
        ("amount", OLD.amount, "distinct"), ("revision", OLD.revision.lower(), "distinct"),
        ("revision", "../file", "alphabetic")])
def test_unsafe_or_ambiguous_profile(tmp_path, field, value, error):
    data = json.loads(INDEX_FILE.read_text())
    data["limits"]["neighbor"][field] = value
    path = tmp_path / "index.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=error):
        load_index_profile(path)


def test_missing_neighbor_is_invalid(tmp_path):
    data = json.loads(INDEX_FILE.read_text())
    del data["limits"]["neighbor"]
    path = tmp_path / "index.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="neighbor"):
        load_index_profile(path)


def test_prompt_must_not_contain_expected_limit(tmp_path):
    data = json.loads(INDEX_FILE.read_text())
    data["question"] += str(NEW.amount)
    path = tmp_path / "index.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="supply the answer"):
        load_index_profile(path)


def test_partial_run_is_not_a_pass():
    with pytest.raises(ValueError, match="Incomplete"):
        index_failures(PROFILE, "full", {})
