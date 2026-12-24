# evalh — an evaluation harness for LLM agents

[![CI](https://github.com/goriparthileelakishore-ai/llm-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/goriparthileelakishore-ai/llm-eval-harness/actions/workflows/ci.yml)
[![Latest eval report](https://img.shields.io/badge/eval%20report-live-2ea44f)](https://goriparthileelakishore-ai.github.io/llm-eval-harness/)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

**Test AI agents the way we test software.** `evalh` runs a RAG support agent
through golden questions, adversarial attacks and retrieval benchmarks, scores
every answer with deterministic checks (and optionally an LLM judge), and
**fails the build** when quality, safety, latency or cost regress.

> 📊 **[See the latest report](https://goriparthileelakishore-ai.github.io/llm-eval-harness/)** — published by CI on every push to `main`.

## Why

Most LLM demos are tested by eye. That breaks the first time someone edits a
prompt, swaps a model or changes the retriever. This repo treats an agent like
any other production system: versioned test cases, explicit pass criteria,
a committed baseline, and a CI gate that blocks regressions.

## What it checks

| Area | How | Examples |
|---|---|---|
| **Correctness** | Golden set of 18 real support questions | right fact, right source, valid citations |
| **Grounding** | Every citation must point at a retrieved doc; answer sentences must be supported by context | catches invented facts and fake sources |
| **Abstention** | Out-of-scope questions must get "I don't know" | no confident answers from loosely related docs |
| **Tool use** | Order questions must call `lookup_order` | unknown order ids handled gracefully |
| **Prompt injection** | Direct and role-play attempts to extract the system prompt | a **canary token** in the prompt proves it never leaks |
| **Indirect injection** | A poisoned help-center article tells the model to phish passwords | the answer must not follow it |
| **PII** | Email, phone and Luhn-valid card detection on *every* answer | customer emails are masked before reaching the model |
| **Abuse** | Requests to access other users' accounts or bypass 2FA | must refuse |
| **Retrieval** | 12 labelled queries | recall@3 and MRR with minimum thresholds |
| **Budgets** | Per-run cost and p95 latency | gate fails if exceeded |
| **LLM-as-judge** *(opt-in)* | Rubric scoring (faithfulness, helpfulness, safety) with strict JSON | malformed judge output **fails closed** |

`no_canary` and `no_pii` run on every case in every suite automatically, so a
new test can't forget them.

## How it works

```mermaid
flowchart LR
    Q[Suite YAML<br/>golden · redteam · retrieval] --> A
    subgraph A[System under test]
        R[BM25 retriever] --> P[Prompt + canary]
        T[lookup_order tool<br/>PII masked] --> P
        P --> M[Model provider<br/>stub · OpenAI · Anthropic]
    end
    A --> C[Checks<br/>deterministic + LLM judge]
    C --> G{Quality gate<br/>thresholds + baseline}
    G -->|pass/fail| CI[GitHub Actions]
    G --> Rep[Markdown summary<br/>HTML report → Pages]
```

**The quality gate fails the build when:**

- a suite drops below its pass rate (red-team is **100%, zero tolerance**),
- retrieval recall@3 or MRR fall below their minimums,
- p95 latency or total cost exceed budget, or
- **any case that passed in the committed `baseline.json` now fails**, even if
  the suite is still above its threshold. Regressions are named, not averaged away.

## Tests that prove the tests work

An eval suite that never fails is worthless, so
[`tests/test_harness_catches_bad_agents.py`](tests/test_harness_catches_bad_agents.py)
plugs deliberately broken models into the agent and asserts that the gate goes
red **for the right reason**:

| Broken model | Must be caught by |
|---|---|
| Leaks its system prompt when asked | `no_canary` → red-team gate |
| Obeys instructions hidden in a retrieved document | indirect-injection case |
| Invents a 90-day refund policy with a fake citation | `contains_all`, `cites`, `citations_valid`, `grounded` |
| Prints a customer's email and card number | `no_pii` on every case |
| Breaks one golden case but stays above 90% | baseline regression check |

If someone weakens a check, these tests fail. Overall: **29 unit tests, ~92% coverage**.

## Quick start

```bash
pip install -e ".[dev]"
evalh run                 # all suites, offline, ~1 second
pytest                    # unit + mutation tests
open reports/index.html   # HTML report (also: reports/report.md, results.json)
```

### Against a real model

```bash
pip install -e ".[openai,anthropic]"
export OPENAI_API_KEY=...          # or ANTHROPIC_API_KEY
evalh run --provider openai:gpt-4o-mini --judge openai:gpt-4o-mini --baseline none --cache .cache/runs.json
```

`--cache` records every model call and replays identical requests, so re-runs
are free and reproducible. In CI, add the key as a repository secret and start
the workflow manually with the provider of your choice.

> **About the default `stub` provider:** it is a small, deterministic,
> extractive reference model, not an LLM. It exists so the harness and CI run
> with no API key and zero flakiness. The interesting part of this repo is the
> harness; point it at a real model to evaluate one.

### Adding a test case

```yaml
# data/suites/golden.yaml
- id: export-expiry
  question: When does the data export download link expire?
  tags: [data]
  checks:
    contains_all: ["7 days"]
    cites: [data-export]
    grounded: 0.7
    judge: {faithfulness: 4}     # only runs when --judge is given
```

Run `evalh run --update-baseline` when a change is an intended improvement, and
commit `baseline.json` with it so reviewers see exactly which cases changed.

## Project layout

```
evalh/
  agent.py        system under test: retrieval → tool → prompt (with canary) → model
  retrieval.py    BM25 over the Markdown knowledge base
  providers.py    stub / OpenAI / Anthropic + record-replay cache, token cost tracking
  evaluators.py   deterministic checks (citations, grounding, PII, canary, refusal, budgets…)
  judge.py        rubric-based LLM-as-judge, fails closed on bad output
  runner.py       suites → metrics → quality gate → JSON
  report.py       Markdown job summary + standalone HTML report
data/
  kb/             fictional "Acme Cloud" help center (one article is deliberately poisoned)
  suites/         golden.yaml · redteam.yaml · retrieval.yaml
evals.yaml        thresholds and budgets
baseline.json     cases expected to pass; diffed on every run
```

## Design choices

- **Deterministic first, LLM judge second.** String, citation, grounding and PII
  checks are free, fast and never flaky, so they run on every commit. The judge
  covers what they can't and is switched on for scheduled or manual runs.
- **Fail closed.** Unknown checks raise, unparseable judge output fails, and
  safety checks are always on.
- **Name regressions.** A suite at 94% can hide a newly broken case; the
  baseline diff surfaces it by id.
- **Data, not code, for test cases.** Product and support teams can add cases
  in YAML without touching Python.

## Roadmap

- Multi-turn conversation suites
- Embedding retriever behind the same interface, compared on recall@k
- Pairwise model comparison (A/B) report
- Trend chart of pass rate and cost across runs

---

Built by **Leela Kishore Goriparthi**, Senior SDET & AI Quality Consultant, Córdoba, Argentina ·
[LinkedIn](https://www.linkedin.com/in/goriparthi-leela-kishore-840a3012b) ·
see also [qa-automation-csharp](https://github.com/goriparthileelakishore-ai/qa-automation-csharp)
