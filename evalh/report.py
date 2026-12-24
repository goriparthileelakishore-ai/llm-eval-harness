"""Markdown (for PRs / the GitHub job summary) and a standalone HTML report."""

from __future__ import annotations

import html
from typing import Any


def _pct(x: float) -> str:
    return f"{x:.0%}"


def markdown(run: dict[str, Any]) -> str:
    s, g = run["summary"], run["gate"]
    out = [
        f"## LLM eval report — `{run['provider']}`",
        "",
        f"**Quality gate: {'✅ PASSED' if g['passed'] else '❌ FAILED'}** · "
        f"{s['passed']}/{s['cases']} cases passed · p50 {s['latency_ms']['p50']:.1f} ms · "
        f"p95 {s['latency_ms']['p95']:.1f} ms · cost ${s['cost_usd']:.4f}",
        "",
    ]
    if g["failures"]:
        out += ["**Gate failures**", ""] + [f"- {f}" for f in g["failures"]] + [""]
    out += ["| Suite | Passed | Pass rate |", "|---|---:|---:|"]
    out += [f"| {name} | {v['passed']}/{v['cases']} | {_pct(v['pass_rate'])} |" for name, v in s["suites"].items()]
    if s["retrieval"]:
        r = s["retrieval"]
        k = next(key for key in r if key.startswith("recall@"))
        out += ["", f"**Retrieval:** {k} = {r[k]:.2f} · MRR = {r['mrr']:.2f} ({r['labelled_cases']} labelled cases)"]
    if s["tags"]:
        out += ["", "| Tag | Pass rate |", "|---|---:|"]
        out += [f"| {t} | {_pct(v['pass_rate'])} ({v['passed']}/{v['cases']}) |" for t, v in s["tags"].items()]
    failed = [r for r in run["results"] if not r["passed"]]
    if failed:
        out += ["", "### Failing cases", ""]
        for r in failed:
            bad = "; ".join(f"`{c['name']}` {c['detail']}" for c in r["checks"] if not c["passed"])
            out.append(f"- **{r['suite']}/{r['id']}** — {bad}")
    return "\n".join(out) + "\n"


_CSS = """
body{font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;margin:2rem auto;max-width:1100px;color:#1f2328;padding:0 1rem}
h1{font-size:1.5rem}.pill{display:inline-block;padding:.15rem .6rem;border-radius:1rem;font-weight:600}
.ok{background:#dafbe1;color:#116329}.bad{background:#ffebe9;color:#a40e26}
table{border-collapse:collapse;width:100%;margin:1rem 0}th,td{border-bottom:1px solid #d0d7de;padding:.45rem .6rem;text-align:left;vertical-align:top}
th{background:#f6f8fa}.muted{color:#656d76}code{background:#f6f8fa;padding:.1rem .3rem;border-radius:4px}
.cards{display:flex;gap:1rem;flex-wrap:wrap}.card{border:1px solid #d0d7de;border-radius:8px;padding:.8rem 1rem;min-width:150px}
.card b{display:block;font-size:1.4rem}
"""


def html_report(run: dict[str, Any]) -> str:
    s, g = run["summary"], run["gate"]
    e = html.escape
    cards = [
        ("Cases passed", f"{s['passed']}/{s['cases']}"),
        ("p95 latency", f"{s['latency_ms']['p95']:.1f} ms"),
        ("Cost", f"${s['cost_usd']:.4f}"),
    ]
    if s["retrieval"]:
        k = next(key for key in s["retrieval"] if key.startswith("recall@"))
        cards += [(k, f"{s['retrieval'][k]:.2f}"), ("MRR", f"{s['retrieval']['mrr']:.2f}")]
    rows = []
    for r in run["results"]:
        checks = "<br>".join(
            f"{'✅' if c['passed'] else '❌'} <code>{e(c['name'])}</code> <span class=muted>{e(c['detail'])}</span>"
            for c in r["checks"])
        rows.append(
            f"<tr><td>{'✅' if r['passed'] else '❌'}</td><td><b>{e(r['suite'])}</b>/{e(r['id'])}</td>"
            f"<td>{e(r['question'])}</td><td>{e(r['answer'])}</td><td>{checks}</td></tr>")
    return f"""<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>LLM eval report</title><style>{_CSS}</style>
<h1>LLM eval report <span class=muted>· {e(run['provider'])}</span></h1>
<p><span class="pill {'ok' if g['passed'] else 'bad'}">Quality gate {'passed' if g['passed'] else 'failed'}</span></p>
{''.join(f'<p class=muted>• {e(f)}</p>' for f in g['failures'])}
<div class=cards>{''.join(f'<div class=card><span class=muted>{e(a)}</span><b>{e(b)}</b></div>' for a, b in cards)}</div>
<table><tr><th>Suite</th><th>Passed</th><th>Pass rate</th></tr>
{''.join(f"<tr><td>{e(n)}</td><td>{v['passed']}/{v['cases']}</td><td>{_pct(v['pass_rate'])}</td></tr>" for n, v in s['suites'].items())}
</table>
<table><tr><th></th><th>Case</th><th>Question</th><th>Answer</th><th>Checks</th></tr>{''.join(rows)}</table>
</html>
"""
