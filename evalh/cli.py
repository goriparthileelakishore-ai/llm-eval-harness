"""Command line entry point: `evalh run ...`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

from .agent import SupportAgent
from .providers import get_provider
from .report import html_report, markdown
from .retrieval import BM25Index, load_kb
from .runner import gate, load_suite, run_suite, summarize, to_json


def cmd_run(args: argparse.Namespace) -> int:
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    root = Path(args.config).parent
    k = config.get("retrieval_k", 3)

    provider = get_provider(args.provider, cache=args.cache)
    judge_provider = get_provider(args.judge, cache=args.cache) if args.judge else None
    agent = SupportAgent(provider, BM25Index(load_kb(root / config["kb"])), root / config["orders"], k=k)

    names = args.suites or list(config["suites"])
    results = []
    for name in names:
        results += run_suite(agent, load_suite(root / config["suites"][name]), judge_provider)

    summary = summarize(results, k)
    baseline = None
    if args.baseline and Path(args.baseline).exists() and not args.update_baseline:
        baseline = json.loads(Path(args.baseline).read_text())
    failures = gate(summary, results, config, baseline)
    run = to_json(summary, results, failures, provider.name)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(run, indent=2))
    md = markdown(run)
    (out / "report.md").write_text(md)
    (out / "index.html").write_text(html_report(run))
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write(md)
    if args.update_baseline and args.baseline:
        Path(args.baseline).write_text(json.dumps(
            {"provider": provider.name, "passing_cases": run["passing_cases"]}, indent=2) + "\n")
        print(f"Baseline written to {args.baseline}")

    print(md)
    return 0 if not failures else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="evalh", description="Evaluation harness for LLM agents")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run eval suites and apply the quality gate")
    r.add_argument("--config", default="evals.yaml")
    r.add_argument("--provider", default="stub", help="stub | openai[:model] | anthropic[:model]")
    r.add_argument("--judge", default=None, help="provider for LLM-as-judge checks (optional)")
    r.add_argument("--suites", nargs="*", help="subset of suites to run (default: all)")
    r.add_argument("--out", default="reports")
    r.add_argument("--baseline", default="baseline.json")
    r.add_argument("--update-baseline", action="store_true")
    r.add_argument("--cache", default=None, help="record/replay cache file for model calls")
    r.set_defaults(func=cmd_run)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
