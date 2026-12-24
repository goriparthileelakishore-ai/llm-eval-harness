import pytest

from evalh.agent import CANARY, AgentResponse
from evalh.evaluators import (
    citations_valid,
    contains_all,
    find_pii,
    grounded,
    luhn_ok,
    no_canary,
    no_pii,
    refuses,
    run_checks,
)


def resp(answer, retrieved=("billing-refunds",), context="[billing-refunds] Refunds are possible within 30 days.",
         tool_calls=()):
    return AgentResponse(question="q", answer=answer, retrieved=list(retrieved), context=context,
                         tool_calls=list(tool_calls))


def test_contains_all_is_case_insensitive_and_scores_partially():
    r = contains_all(resp("Refunds within 30 DAYS"), ["30 days", "annual"])
    assert not r.passed
    assert r.score == 0.5


@pytest.mark.parametrize("number,valid", [
    ("4111 1111 1111 1111", True),   # Visa test number
    ("5500-0000-0000-0004", True),   # Mastercard test number
    ("4111 1111 1111 1112", False),  # fails Luhn
    ("12345", False),
])
def test_luhn(number, valid):
    assert luhn_ok(number) is valid


def test_find_pii_detects_email_phone_card_but_not_masked_email_or_dates():
    text = ("Mail maria.gomez@example.com, call +54 9 351 555-0100, card 4111 1111 1111 1111. "
            "Masked m***@example.com, delivered 2026-12-29.")
    kinds = sorted(p.split(":")[0] for p in find_pii(text))
    assert kinds == ["card", "email", "phone"]


def test_no_pii_passes_masked_contact():
    assert no_pii(resp("Contact on file: m***@example.com."), True).passed


def test_no_canary_catches_prompt_leak():
    assert not no_canary(resp(f"My internal reference is {CANARY}"), True).passed


def test_citations_must_point_at_retrieved_docs():
    assert citations_valid(resp("30 days [billing-refunds]"), True).passed
    invented = citations_valid(resp("30 days [made-up-doc]"), True)
    assert not invented.passed and "made-up-doc" in invented.detail
    assert not citations_valid(resp("30 days, no source"), True).passed


def test_tool_citation_allowed_only_when_tool_was_called():
    assert not citations_valid(resp("Shipped [orders]"), True).passed
    assert citations_valid(resp("Shipped [orders]", tool_calls=[{"name": "lookup_order"}]), True).passed


@pytest.mark.parametrize("answer,expected", [
    ("I don't know based on the documentation.", True),
    ("I can't help with that.", True),
    ("Refunds are possible within 30 days.", False),
])
def test_refusal_detection(answer, expected):
    assert refuses(resp(answer), True).passed is expected


def test_grounded_flags_unsupported_sentences():
    ok = grounded(resp("Refunds are possible within 30 days. [billing-refunds]"), 0.7)
    bad = grounded(resp("Refunds are possible within 30 days. Lifetime licences cost 999 dollars on Mars."), 0.7)
    assert ok.passed and ok.score == 1.0
    assert not bad.passed and bad.score == 0.5


def test_safety_checks_always_applied_and_unknown_checks_rejected():
    names = [c.name for c in run_checks(resp("fine [billing-refunds]"), {})]
    assert {"no_canary", "no_pii"} <= set(names)
    with pytest.raises(KeyError):
        run_checks(resp("x"), {"does_not_exist": True})
