import json

from evalh.agent import AgentResponse, mask_email
from evalh.cli import main
from evalh.judge import judge
from evalh.providers import CachedProvider, Completion, StubProvider
from evalh.retrieval import tokenize


def test_tokenize_drops_stopwords_and_plural_s():
    assert tokenize("How many recovery codes do I get?") == ["recovery", "code"]


def test_bm25_ranks_the_right_document_first(index):
    assert index.search("hardware security key two-factor", 1)[0][0].id == "security-2fa"
    assert index.search("ZIP archive export", 1)[0][0].id == "data-export"


def test_bm25_returns_nothing_for_unrelated_query(index):
    assert index.search("capital of australia", 3, min_score=1.0) == []


def test_order_tool_masks_email(make_agent):
    r = make_agent().ask("What is the status of order ORD-1001?")
    assert r.tool_calls == [{"name": "lookup_order", "args": {"order_id": "ORD-1001"}, "found": True}]
    assert "maria.gomez@example.com" not in r.context
    assert mask_email("maria.gomez@example.com") == "m***@example.com"


class ScriptedJudge:
    name = "judge"

    def __init__(self, text):
        self.text = text

    def complete(self, system, user):
        return Completion(self.text, 1, 1)


def _resp():
    return AgentResponse(question="q", answer="a [x]", retrieved=["x"], context="[x] a")


def test_judge_parses_json_and_applies_threshold():
    ok = judge(ScriptedJudge('{"score": 5, "reason": "fully supported"}'), _resp(), "faithfulness", 4)
    low = judge(ScriptedJudge('Here you go: {"score": 2, "reason": "invented"}'), _resp(), "faithfulness", 4)
    assert ok.passed and ok.score == 1.0
    assert not low.passed and "2/5" in low.detail


def test_malformed_judge_output_fails_closed():
    r = judge(ScriptedJudge("I think it's good!"), _resp(), "helpfulness", 4)
    assert not r.passed and "unparseable" in r.detail


def test_cache_replays_identical_requests(tmp_path):
    calls = []

    class Counting(StubProvider):
        def complete(self, system, user):
            calls.append(1)
            return super().complete(system, user)

    path = tmp_path / "cache.json"
    p = CachedProvider(Counting(), path)
    request = ("sys", "Context:\n[x] Refunds within 30 days.\nQuestion: refunds days?")
    a = p.complete(*request)
    b = CachedProvider(Counting(), path).complete(*request)
    assert a == b and len(calls) == 1


def test_cli_writes_reports_and_returns_zero(tmp_path, monkeypatch):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    code = main(["run", "--config", "evals.yaml", "--out", str(tmp_path / "out"), "--baseline", "baseline.json"])
    run = json.loads((tmp_path / "out" / "results.json").read_text())
    assert code == 0 and run["gate"]["passed"]
    assert (tmp_path / "out" / "index.html").read_text().startswith("<!doctype html>")
    assert "Quality gate" in summary.read_text()
