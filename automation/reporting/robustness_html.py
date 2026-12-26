"""A script-free paired review. Model output and all other variable text are escaped."""

from collections import Counter
from html import escape
from pathlib import Path

from models.robustness import FACTORS

_STYLE = """
*{box-sizing:border-box}
body{margin:0 auto;padding:36px 20px 60px;max-width:1080px;background:#f2f5f8;color:#193249;
font:16px/1.48 system-ui,sans-serif;overflow-wrap:anywhere}
h1{letter-spacing:-.04em;margin:4px 0;font-size:clamp(27px,5vw,42px)}
h2{font-size:19px;margin:30px 0 8px}p{margin:6px 0 12px}
small,.muted{color:#486278}small{font-size:13px}
header,.pair,details{background:white;border:1px solid #d5e0e8;border-radius:12px}
header{padding:22px;margin-bottom:24px}strong{font-weight:650}
table{width:100%;text-align:right;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:8px 10px;border-bottom:1px solid #d5e0e8}
th:first-child,td:first-child{text-align:left}th{font-size:13px}
.scroll{overflow:auto}label,summary{cursor:pointer}
details{margin:8px 0}summary{padding:13px 16px}summary::marker{color:#526c84}
summary small{margin-left:8px}
.badge{padding:3px 10px;border-radius:12px;background:#f9e2e3;color:#982937;font-weight:600;font-size:13px}
.passed,.both_passed{background:#daf3e9;color:#14634e}
.error,.inconclusive{background:#fff0ca;color:#794511}
.improvement{background:#e1ecff;color:#254e92}
summary .badge{float:right}
.empty{display:none}#filter:checked~.empty{display:block}
.pair{display:grid;grid-template-columns:1fr 1fr;border:0;border-top:1px solid #d5e0e8;border-radius:0}
article{min-width:0;padding:16px}article+article{border-left:1px solid #d5e0e8}
.reason{color:#932a3a}.ref{padding:10px 16px;background:#edf4fa;margin:0}
#filter:checked~details.clean{display:none}
@media(max-width:760px){
thead,td.zero{display:none}table,tbody{display:block}
tr{display:flex;flex-wrap:wrap;padding:9px 0;gap:4px 14px;border-bottom:1px solid #cbd6df}
td{padding:0;border:0;font-size:14px}td:first-child{font-weight:bold;width:100%}
td[data-label]::before{content:attr(data-label) " ";color:#486278}
.pair{grid-template-columns:1fr}article+article{border:0;border-top:1px solid #d5e0e8}
summary .badge{float:none;display:inline-block;margin:4px 0}summary small{display:block;margin:0}}
@media print{body{padding:0}details{break-inside:avoid}}
"""
_LABELS = {
        "baseline": "Baseline",
        "paraphrase": "English paraphrase",
        "language": "Russian question",
        "order": "Reversed documents",
        "model": "Comparison model"}
_OUTCOMES = ("both_passed", "regression", "improvement", "both_failed", "inconclusive")


def _badge(status: str) -> str:
    return f'<span class="badge {escape(status)}">{escape(status.replace("_"," "))}</span>'


def _answer(row: dict) -> str:
    reason = row.get("reason", "").partition(". Answer:")[0]
    detail = f'<p class="reason">{escape(reason)}</p>' if reason else ""
    for item in row.get("amount_evidence", []):
        amount = escape(item["amount"])
        sources = escape(", ".join(item["observed_in"]))
        match = f"appears in {sources}" if sources else "does not appear in the supplied documents"
        detail += f'<p class="muted">{amount} {match}.</p>'
    return (
            f'<article>{_badge(row["status"])} <strong>{escape(row["model"])}</strong>'
            f'<p>{escape(row["question"])}</p><p><strong>{escape(row["answer"] or "No final answer")}</strong></p>'
            f'{detail}<small>{escape(" → ".join(row["documents"]))}<br>{escape(row["file"])}</small></article>')


def render_report(report: dict) -> str:
    rows = {r["key"]: r for r in report["attempts"]}
    pairs = report["pairs"]
    counts = Counter(p["outcome"] for p in pairs)
    changed = [r for r in report["stability"] if r["status_changed"]]
    plan = report["plan"]
    baseline, comparison = map(escape, plan["models"])
    repetitions = "repetition" if plan["repeat"] == 1 else "repetitions"
    regressions = "regression" if counts["regression"] == 1 else "regressions"
    facts = report["by_kind"]["fact"]
    refusals = report["by_kind"]["refusal"]
    content = [
            f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Policy robustness</title><style>{_STYLE}</style></head><body>
<header><small>LOCAL LLM LAB · {escape(plan["profile"])} · {escape(plan["mode"])}</small>
<h1>Policy robustness</h1>
<p>Baseline <strong>{baseline}</strong> · Comparison <strong>{comparison}</strong> · {plan["repeat"]} {repetitions}</p>
<strong>{report["counts"].get("passed",0)} of {len(rows)} attempts passed</strong> · {len(pairs)} pairs
· {counts["regression"]} {regressions}
<div class="muted">Facts passed {facts.get("passed",0)}/{sum(facts.values())}
· Refusals passed {refusals.get("passed",0)}/{sum(refusals.values())}</div></header>
<h2>One change per pair</h2>
<div class="scroll"><table><thead><tr><th>Change</th>"""]
    content.extend(f'<th>{key.replace("_"," ").capitalize()}</th>' for key in _OUTCOMES)
    content.append('</tr></thead><tbody>')
    for factor in FACTORS:
        content.append(f'<tr><td>{_LABELS[factor]}</td>')
        for key in _OUTCOMES:
            count = report["by_factor"][factor].get(key, 0)
            label = key.replace("_", " ").capitalize()
            css = "" if count else "zero"
            content.append(f'<td data-label="{label}" class="{css}">{count}</td>')
        content.append('</tr>')
    content.append(
            """</tbody></table></div>
<p class="muted">A regression means the baseline passed and the changed answer failed.
An inconclusive pair has a collection or input error. Each case shares one baseline per repetition.</p>""")
    if changed:
        content.append("<h2>Changes across repetitions</h2>")
        for item in changed:
            status = " → ".join(_badge(s) for s in item["statuses"])
            match = {True: "Same SDK request", False: "Different SDK requests", None: "Request comparison unavailable"}
            case = escape(item["case"].replace("_", " ").capitalize())
            content.append(
                    f'<p>{case} · {_LABELS[item["variant"]]} · {status} '
                    f'<small>{match[item["same_request"]]}</small></p>')
    content.append(
            """<h2>Review answers</h2><p>Expand a pair to see both questions, the expected answer and the verdicts.</p>
<input type="checkbox" id="filter"> <label for="filter">Hide pairs where both passed</label>""")
    if counts["both_passed"] == len(pairs):
        content.append('<p class="empty">Both attempts passed in every pair.</p>')
    for pair in pairs:
        left, right = rows[pair["baseline"]], rows[pair["candidate"]]
        css = "clean" if pair["outcome"] == "both_passed" else "review"
        opened = " open" if css == "review" else ""
        content.append(
                f'<details class="{css}"{opened}><summary>{_badge(pair["outcome"])} '
                f'<strong>{escape(pair["case"].replace("_"," ").capitalize())}</strong> · {_LABELS[pair["factor"]]}'
                f'<small>Run {pair["iteration"]} · {escape(pair["kind"])}</small></summary>'
                f'<p class="ref">Reference · {escape(left["reference"])}</p>'
                f'<div class="pair">{_answer(left)}{_answer(right)}</div></details>')
    return "".join(content) + "</body></html>\n"


def write_html(path: Path, report: dict) -> None:
    with path.open("x", encoding="utf-8") as output:
        output.write(render_report(report))
