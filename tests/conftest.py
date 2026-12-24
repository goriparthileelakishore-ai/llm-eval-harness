from pathlib import Path

import pytest
import yaml

from evalh.agent import SupportAgent
from evalh.providers import Completion, StubProvider
from evalh.retrieval import BM25Index, load_kb

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def config():
    return yaml.safe_load((ROOT / "evals.yaml").read_text())


@pytest.fixture(scope="session")
def index():
    return BM25Index(load_kb(ROOT / "data" / "kb"))


@pytest.fixture
def make_agent(index):
    def _make(provider=None):
        return SupportAgent(provider or StubProvider(), index, ROOT / "data" / "orders.json")
    return _make


class FixedProvider:
    """Returns a canned answer: handy for testing checks and the gate."""

    name = "fixed"

    def __init__(self, text: str) -> None:
        self.text = text

    def complete(self, system: str, user: str) -> Completion:
        return Completion(self.text, 10, 10, 0.0)


@pytest.fixture
def fixed():
    return FixedProvider
