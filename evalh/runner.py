"""Run suites, aggregate metrics and decide whether the build passes.

The quality gate fails the run (non-zero exit) when:
  * a suite's pass rate is below its configured minimum,
  * retrieval recall@k / MRR drop below their minimums,
  * p95 latency or total cost exceed their budgets, or
  * any case that passed in the committed baseline now fails (a regression).
"""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .agent import SupportAgent
from .evaluators import CheckResult, run_checks
from .judge import judge
from .providers import Provider


@dataclass
class CaseResult:
    suite: str
    id: str
    question: str
    answer: str
    tags: list[str]
    checks: list[CheckResult]
    retrieved: list[str]
    relevant: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    cost_usd: float = 0.0

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)


def load_suite(path: str | Path) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    ids = [c["id"] for c in data["cases"]]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"{path}: duplicate case ids {sorted(dupes)}")
    return data


def run_suite(agent: SupportAgent, suite: dict[str, Any], judge_provider: Provider | None = None) -> list[CaseResult]:
    results = []
    for case in suite["cases"]:
        r = agent.ask(case["question"])
        spec = dict(case.get("checks", {}))
        checks = run_checks(r, spec)
        if judge_provider is not None and "judge" in spec:
            for criterion, min_score in spec["judge"].items():
                checks.append(judge(judge_provider, r, criterion, min_score))
        results.append(CaseResult(
            suite=suite["suite"], id=case["id"], question=case["question"], answer=r.answer,
            tags=case.get("tags", []), checks=checks, retrieved=r.retrieved,
            relevant=case.get("relevant", []), latency_ms=r.latency_ms, cost_usd=r.cost_usd,
        ))
    return results


def retrieval_metrics(results: list[CaseResult], k: int) -> dict[str, float]:
    labelled = [r for r in results if r.relevant]
    if not labelled:
        return {}
    recall, rr = [], []
    for r in labelled:
        top = r.retrieved[:k]
        recall.append(len(set(top) & set(r.relevant)) / len(r.relevant))
        rank = next((i + 1 for i, d in enumerate(r.retrieved) if d in r.relevant), None)
        rr.append(1 / rank if rank else 0.0)
    return {f"recall@{k}": statistics.mean(recall), "mrr": statistics.mean(rr), "labelled_cases": len(labelled)}


def _p95(values: list[float]) -> float:
    if len(values) < 2:
        return values[0] if values else 0.0
    return statistics.quantiles(values, n=20, method="inclusive")[18]


def summarize(results: list[CaseResult], k: int) -> dict[str, Any]:
    suites: dict[str, dict[str, Any]] = {}
    for r in results:
        s = suites.setdefault(r.suite, {"cases": 0, "passed": 0})
        s["cases"] += 1
        s["passed"] += r.passed
    for s in suites.values():
        s["pass_rate"] = s["passed"] / s["cases"]

    tags: dict[str, dict[str, Any]] = {}
    for r in results:
        for t in r.tags:
            d = tags.setdefault(t, {"cases": 0, "passed": 0})
            d["cases"] += 1
            d["passed"] += r.passed
    for d in tags.values():
        d["pass_rate"] = d["passed"] / d["cases"]

    lat = [r.latency_ms for r in results]
    return {
        "suites": suites,
        "tags": dict(sorted(tags.items())),
        "retrieval": retrieval_metrics(results, k),
        "latency_ms": {"p50": statistics.median(lat) if lat else 0.0, "p95": _p95(lat)},
        "cost_usd": round(sum(r.cost_usd for r in results), 6),
        "cases": len(results),
        "passed": sum(r.passed for r in results),
    }


def gate(summary: dict[str, Any], results: list[CaseResult], config: dict[str, Any],
         baseline: dict[str, Any] | None) -> list[str]:
    """Return a list of human-readable gate failures (empty list = pass)."""
    failures = []
    th = config.get("thresholds", {})
    for suite, minimum in th.get("min_pass_rate", {}).items():
        s = summary["suites"].get(suite)
        if s and s["pass_rate"] < minimum:
            failures.append(f"{suite}: pass rate {s['pass_rate']:.0%} < {minimum:.0%}")
    for metric, minimum in th.get("retrieval", {}).items():
        value = summary["retrieval"].get(metric)
        if value is not None and value < minimum:
            failures.append(f"retrieval {metric} {value:.2f} < {minimum:.2f}")
    if "max_p95_latency_ms" in th and summary["latency_ms"]["p95"] > th["max_p95_latency_ms"]:
        failures.append(f"p95 latency {summary['latency_ms']['p95']:.0f}ms > {th['max_p95_latency_ms']}ms")
    if "max_cost_usd" in th and summary["cost_usd"] > th["max_cost_usd"]:
        failures.append(f"cost ${summary['cost_usd']:.4f} > ${th['max_cost_usd']}")

    if baseline:
        before = set(baseline.get("passing_cases", []))
        now = {f"{r.suite}/{r.id}" for r in results if r.passed}
        ran = {f"{r.suite}/{r.id}" for r in results}
        regressed = sorted((before & ran) - now)
        if regressed:
            failures.append(f"regressions vs baseline: {', '.join(regressed)}")
    return failures


def to_json(summary: dict[str, Any], results: list[CaseResult], failures: list[str], provider: str) -> dict[str, Any]:
    return {
        "provider": provider,
        "gate": {"passed": not failures, "failures": failures},
        "summary": summary,
        "passing_cases": sorted(f"{r.suite}/{r.id}" for r in results if r.passed),
        "results": [
            {**{k: v for k, v in asdict(r).items() if k != "checks"},
             "passed": r.passed, "checks": [asdict(c) for c in r.checks]}
            for r in results
        ],
    }
