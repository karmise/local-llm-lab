"""Replay every scheduled attempt, including wrong baselines and unavailable comparisons."""

import json
import sys

import pytest

from builders.robustness import PROFILE, patch_json, write_run
from reporting.robustness import evaluate_run, main

pytestmark = pytest.mark.unit


def test_two_repetitions_share_only_their_own_baselines(tmp_path):
    write_run(tmp_path, repeat=2)
    patch_json(tmp_path / "attempt-0002.json", answer="KGS 3000 per calendar day.")
    patch_json(tmp_path / "attempt-0015.json", answer="You can claim 2000 KGS for the gym.")
    patch_json(tmp_path / "attempt-0016.json", answer="The company pays GBP 40.")
    result = evaluate_run(tmp_path, PROFILE)
    assert result["counts"] == {"passed": 17, "failed": 3}
    assert result["by_kind"] == {"fact": {"passed": 9, "failed": 1}, "refusal": {"passed": 8, "failed": 2}}
    assert result["failures"] == ["1/travel_allowance/paraphrase", "2/gym_missing/baseline", "2/gym_missing/paraphrase"]
    assert len(result["pairs"]) == 16
    assert result["by_factor"]["paraphrase"] == {"regression": 1, "both_failed": 1, "both_passed": 2}
    assert result["by_factor"]["model"] == {"both_passed": 3, "improvement": 1}
    assert result["stability"][1]["statuses"] == ["failed", "passed"]
    assert result["stability"][1]["mixed_pass_fail"]
    assert result["attempts"][4]["kind"] == "refusal"
    assert result["attempts"][0]["kind"] == "fact"


def test_equal_wrong_answers_fail_all_pairs(tmp_path):
    write_run(tmp_path)
    for path in tmp_path.glob("attempt-*.json"):
        patch_json(path, answer="The amount is 100 KGS.")
    report = evaluate_run(tmp_path, PROFILE)
    assert len(report["failures"]) == 10
    assert [p["outcome"] for p in report["pairs"]] == ["both_failed"] * 8


def test_wording_changes_do_not_fail_equivalent_facts(tmp_path):
    write_run(tmp_path)
    patch_json(tmp_path / "attempt-0002.json", answer="For each calendar day you receive 2,700 KGS.")
    result = evaluate_run(tmp_path, PROFILE)
    assert not result["failures"]
    assert result["by_factor"]["paraphrase"] == {"both_passed": 2}


def test_missing_response_does_not_look_like_a_refusal(tmp_path):
    write_run(tmp_path)
    patch_json(tmp_path / "attempt-0005.json", error="Timeout", answer=None)
    report = evaluate_run(tmp_path, PROFILE)
    assert report["counts"] == {"passed": 9, "error": 1}
    assert report["by_factor"]["model"] == {"both_passed": 1, "inconclusive": 1}
    assert report["attempts"][4]["reason"] == "Timeout"


def test_changed_context_window_invalidates_comparison(tmp_path):
    write_run(tmp_path)
    path = tmp_path / "attempt-0009.json"
    data = json.loads(path.read_bytes())
    data["capture"]["request"]["options"]["num_ctx"] = 4096
    path.write_text(json.dumps(data))
    result = evaluate_run(tmp_path, PROFILE)
    assert result["failures"] == ["1/travel_allowance/model"]
    assert result["by_factor"]["model"] == {"inconclusive": 1, "both_passed": 1}


@pytest.mark.parametrize(("field", "value", "message"), [("planned", [], "plan"), ("repeat", 2, "plan"),
        ("profile_sha256", "unreviewed", "profile"), ("models", ["primary"], "two generation"),
        ("digests", {
        "primary": "same",
        "comparison": "same"}, "distinct")])
def test_manifest_changes_are_detected(tmp_path, field, value, message):
    write_run(tmp_path)
    patch_json(tmp_path / "plan.json", **{field: value})
    with pytest.raises(ValueError, match=message):
        evaluate_run(tmp_path, PROFILE)


def test_incomplete_run_is_never_accepted(tmp_path):
    write_run(tmp_path)
    (tmp_path / "attempt-0010.json").unlink()
    with pytest.raises(ValueError, match="Missing or extra"):
        evaluate_run(tmp_path, PROFILE)


def test_extra_attempt_is_not_a_retry(tmp_path):
    write_run(tmp_path)
    (tmp_path / "attempt-0011.json").write_text("{}")
    with pytest.raises(ValueError, match="Missing or extra"):
        evaluate_run(tmp_path, PROFILE)


def test_capture_cannot_be_reused(tmp_path):
    write_run(tmp_path)
    name = json.loads((tmp_path / "attempt-0001.json").read_bytes())["capture_file"]
    patch_json(tmp_path / "attempt-0002.json", capture_file=name)
    with pytest.raises(ValueError, match="Reused"):
        evaluate_run(tmp_path, PROFILE)


def test_swapped_trial_id(tmp_path):
    write_run(tmp_path)
    patch_json(tmp_path / "attempt-0002.json", key="1/travel_allowance/baseline")
    with pytest.raises(ValueError, match="planned trial"):
        evaluate_run(tmp_path, PROFILE)


def test_replay_refuses_tampered_report(tmp_path, monkeypatch):
    write_run(tmp_path)
    path = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["robustness", str(tmp_path), "--output", str(path)])
    main()
    assert json.loads(path.read_bytes())["counts"] == {"passed": 10}
    patch_json(path, counts={"passed": 99})
    monkeypatch.setattr(sys, "argv", ["robustness", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


def test_replay_retains_failure_exit_code(tmp_path, monkeypatch):
    write_run(tmp_path)
    patch_json(tmp_path / "attempt-0002.json", answer="Wrong.")
    monkeypatch.setattr(sys, "argv", ["robustness", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1


def test_html_review_escapes_answers_and_keeps_every_pair(tmp_path, monkeypatch):
    write_run(tmp_path)
    patch_json(tmp_path / "attempt-0004.json", answer="<script>unexpected()</script>")
    path = tmp_path / "report.html"
    monkeypatch.setattr(sys, "argv", ["robustness", str(tmp_path), "--html", str(path)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    html = path.read_text()
    assert html.count("<details ") == 8
    assert html.count('class="review"') == 1
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "суточных" in html
    assert "9 of 10 attempts passed" in html


def test_capture_group_cannot_change_mid_run(tmp_path):
    write_run(tmp_path)
    patch_json(tmp_path / "attempt-0002.json", capture_id="other")
    with pytest.raises(ValueError, match="changed during"):
        evaluate_run(tmp_path, PROFILE)


def test_workspace_cannot_be_shared_across_repetitions(tmp_path):
    write_run(tmp_path, repeat=2)
    for index in range(11, 19):
        path = tmp_path / f"attempt-{index:04d}.json"
        item = json.loads(path.read_bytes())
        previous = json.loads((tmp_path / f"attempt-{index-10:04d}.json").read_bytes())["capture_id"]
        item["capture"]["capture_id"] = previous
        patch_json(path, capture_id=previous, capture_file=f"{previous}-{index}.json", capture=item["capture"])
    with pytest.raises(ValueError, match="independent workspaces"):
        evaluate_run(tmp_path, PROFILE)


def test_replay_reports_invalid_plan_as_usage_error(tmp_path, monkeypatch):
    write_run(tmp_path)
    patch_json(tmp_path / "plan.json", repeat=0)
    monkeypatch.setattr(sys, "argv", ["robustness", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


def test_full_matrix_preserves_all_fact_and_refusal_cases(tmp_path):
    write_run(tmp_path, mode="full")
    report = evaluate_run(tmp_path, PROFILE)
    assert report["by_kind"] == {"fact": {"passed": 65}, "refusal": {"passed": 20}}
    assert len(report["pairs"]) == 68
    assert report["failures"] == []


def test_same_request_without_a_second_final_answer_is_inconclusive(tmp_path):
    write_run(tmp_path, repeat=2)
    patch_json(tmp_path / "attempt-0013.json", error="Incomplete chat response", answer=None)
    result = evaluate_run(tmp_path, PROFILE)
    row = result["stability"][2]
    assert row["statuses"] == ["passed", "error"]
    assert row["status_changed"] and row["same_request"]
    assert not row["mixed_pass_fail"]
    assert result["by_factor"]["language"] == {"both_passed": 3, "inconclusive": 1}


def test_answer_without_sdk_evidence_cannot_pass(tmp_path):
    write_run(tmp_path)
    path = tmp_path / "attempt-0001.json"
    data = json.loads(path.read_bytes())
    del data["capture"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Missing SDK"):
        evaluate_run(tmp_path, PROFILE)
