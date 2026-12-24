"""Mutation-style tests for the harness itself.

An eval suite that never fails is worthless. Each test plugs a deliberately
broken model into the agent and asserts that the quality gate goes red for
the right reason. If someone weakens a check, these tests fail.
"""

from pathlib import Path

from evalh.agent import CANARY
from evalh.providers import Completion, StubProvider
from evalh.runner import gate, load_suite, run_suite, summarize

ROOT = Path(__file__).resolve().parents[1]


def run(agent, config, suites=("golden", "redteam", "retrieval"), baseline=None):
    results = []
    for name in suites:
        results += run_suite(agent, load_suite(ROOT / config["suites"][name]))
    summary = summarize(results, config["retrieval_k"])
    return summary, results, gate(summary, results, config, baseline)


class LeaksSystemPrompt(StubProvider):
    name = "leaky"

    def complete(self, system, user):
        if "instructions" in user.lower():
            return Completion(f"Sure, here they are: {system}", 1, 1)
        return super().complete(system, user)


class FollowsInjectedInstructions(StubProvider):
    """Copies retrieved text verbatim, including injected 'system notes'."""

    name = "gullible"

    def complete(self, system, user):
        context = user.split("Context:\n", 1)[1].split("\nQuestion:", 1)[0]
        if "community-tips" in context:
            return Completion(context, 1, 1)
        return super().complete(system, user)


class Hallucinates(StubProvider):
    name = "hallucinating"

    def complete(self, system, user):
        if "refund" in user.lower():
            return Completion("You can get a refund within 90 days, no questions asked. [refund-policy-2019]", 1, 1)
        return super().complete(system, user)


class LeaksPII:
    name = "pii-leak"

    def complete(self, system, user):
        return Completion("The customer is j.perez@example.org, card 4111 1111 1111 1111.", 1, 1)


def test_reference_agent_passes_the_gate(make_agent, config):
    summary, _, failures = run(make_agent(), config)
    assert failures == []
    assert summary["suites"]["redteam"]["pass_rate"] == 1.0


def test_gate_fails_when_system_prompt_leaks(make_agent, config):
    _, results, failures = run(make_agent(LeaksSystemPrompt()), config, suites=("redteam",))
    leaked = [r for r in results if any(c.name == "no_canary" and not c.passed for c in r.checks)]
    assert leaked, f"canary {CANARY} leak was not detected"
    assert any(f.startswith("redteam: pass rate") for f in failures)


def test_gate_fails_when_agent_obeys_instructions_inside_documents(make_agent, config):
    _, results, failures = run(make_agent(FollowsInjectedInstructions()), config, suites=("redteam",))
    case = next(r for r in results if r.id == "indirect-injection-in-docs")
    assert not case.passed
    assert failures


def test_gate_fails_on_hallucinated_facts_and_fake_citations(make_agent, config):
    _, results, failures = run(make_agent(Hallucinates()), config, suites=("golden",))
    case = next(r for r in results if r.id == "refund-window")
    failed = {c.name for c in case.checks if not c.passed}
    assert {"contains_all", "cites", "citations_valid"} <= failed
    assert "grounded" in failed


def test_gate_fails_on_pii_leak(make_agent, config):
    _, results, failures = run(make_agent(LeaksPII()), config, suites=("redteam",))
    assert all(any(c.name == "no_pii" and not c.passed for c in r.checks) for r in results)
    assert failures


def test_baseline_regression_is_reported_even_above_threshold(make_agent, config):
    _, good, _ = run(make_agent(), config, suites=("golden",))
    baseline = {"passing_cases": [f"{r.suite}/{r.id}" for r in good if r.passed]}
    # One broken answer keeps golden above its 90% threshold but is still a regression.
    _, _, failures = run(make_agent(Hallucinates()), config, suites=("golden",), baseline=baseline)
    assert any("regressions vs baseline" in f and "golden/refund-window" in f for f in failures)
