"""Simple self-contained HTML summary report generator."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any


def write_html_report(report: dict[str, Any], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, v in report.items():
        rows.append(f"<tr><td>{html.escape(str(k))}</td><td><pre>{html.escape(str(v))}</pre></td></tr>")
    body = (
        "<!doctype html><html><head><meta charset='utf-8'><title>CloudDesk Eval Report</title>"
        "<style>body{font-family:sans-serif;margin:2rem}table{border-collapse:collapse;width:100%}"
        "td,th{border:1px solid #ccc;padding:8px;text-align:left;vertical-align:top}</style></head>"
        "<body><h1>CloudDesk Evaluation Report</h1><table><tr><th>Section</th><th>Result</th></tr>"
        + "\n".join(rows)
        + "</table></body></html>"
    )
    output_path.write_text(body, encoding="utf-8")
    return output_path
