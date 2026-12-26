"""No chat calls. Measure identical questions before and after indexing competing documents."""

import pytest

from evaluation.multidoc import coverage_summary

pytestmark = [pytest.mark.api, pytest.mark.multidoc]


def test_compare_policy_search(source_profile, measure_search, add_candidates, save_multidoc):
    baseline = [measure_search(case) for case in source_profile.cases]
    add_candidates()
    expanded = [measure_search(case) for case in source_profile.cases]
    summary = {
            "baseline": coverage_summary(baseline, "raw"),
            **{
            key: coverage_summary(expanded, key)
            for key in ("raw", "filtered", "reranked")}}
    path = save_multidoc("search", {"baseline": baseline, "expanded": expanded, "summary": summary})
    print(summary)
    missing = [(phase, row["case"]) for phase, rows in (("baseline", baseline), ("expanded", expanded)) for row in rows
            if row["required_fragments"] and row["raw"]["complete_rank"] is None]
    assert not missing, f"Missing governing passages in top four for {missing}. See {path}"
