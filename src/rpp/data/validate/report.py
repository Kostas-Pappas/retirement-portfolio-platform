"""Data-quality report for one bundle: JSON (machine) and Markdown (for PK)."""

from __future__ import annotations

from collections import Counter
from typing import Any

from rpp.data.validate.issues import Issue, Severity


def report_json(
    bundle_id: str, accepted: bool, issues: list[Issue], context: dict[str, Any]
) -> dict[str, Any]:
    counts = Counter(str(i.severity) for i in issues)
    return {
        "bundle_id": bundle_id,
        "accepted": accepted,
        "counts": {s.value: counts.get(s.value, 0) for s in Severity},
        "issues": [i.as_json() for i in issues],
        **context,
    }


def report_markdown(rep: dict[str, Any]) -> str:
    verdict = "ACCEPTED" if rep["accepted"] else "REJECTED (critical issues block ingestion)"
    c = rep["counts"]
    lines = [
        f"# Data-quality report: {rep['bundle_id']}",
        "",
        f"**Verdict:** {verdict}",
        "",
        f"Critical: {c['critical']} · Warnings: {c['warning']} · Info: {c['info']}",
        "",
    ]
    if rep.get("row_counts"):
        lines += ["## Rows ingested", "", "| Table | Rows |", "|---|---:|"]
        lines += [f"| {t} | {n:,} |" for t, n in rep["row_counts"].items()]
        lines.append("")
    if rep.get("queries"):
        lines += ["## Queries", "", "| Query | Status | Rows | Required |", "|---|---|---:|---|"]
        for q in rep["queries"]:
            rows = "" if q.get("rows") is None else q["rows"]
            lines.append(
                f"| {q['query_id']} | {q['status']} | {rows} | "
                f"{'yes' if q['required'] else 'no'} |"
            )
        lines.append("")
    for sev in Severity:
        items = [i for i in rep["issues"] if i["severity"] == sev.value]
        if not items:
            continue
        lines += [f"## {sev.value.capitalize()}", "", "| Rule | Security | Date | Detail |"]
        lines.append("|---|---|---|---|")
        for i in items:
            detail = i["message"].replace("|", "/")
            lines.append(f"| {i['rule']} | {i['id'] or ''} | {i['value_date'] or ''} | {detail} |")
        lines.append("")
    lines += [
        "## Rules and thresholds",
        "",
        "```",
        f"publication rules: {rep.get('rules')}",
        f"thresholds: {rep.get('thresholds')}",
        "```",
        "",
        "Not checked in step 5.2: exchange holiday calendars, proxy splice continuity and "
        "holdings-weight sums (step 5.4).",
        "",
    ]
    return "\n".join(lines)
