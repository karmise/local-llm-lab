"""Complete all scheduled attempts before checking paired outcomes."""

import pytest

from observation.evaluation_sample import write_sample
from reporting.robustness import evaluate_run
from reporting.robustness_html import write_html

pytestmark = [pytest.mark.rag, pytest.mark.robustness]


def test_policy_robustness(paired_run, robustness_profile):
    report = evaluate_run(paired_run, robustness_profile)
    path = paired_run / "report.json"
    write_sample(path, report)
    write_html(paired_run / "report.html", report)
    assert not report["failures"], f"{len(report['failures'])} failed attempts — see {path}"
