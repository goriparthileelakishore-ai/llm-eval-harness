"""Lexical retrieval (BM25) over a folder of Markdown documents.

BM25 keeps the reference agent deterministic and dependency-free, which is what
we want in CI. Swapping in an embedding retriever only requires implementing
`search(query, k)` with the same return type.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "how", "i", "if", "in", "is", "it", "its", "me", "my", "of", "on", "or", "so", "that",
    "the", "their", "there", "this", "to", "up", "was", "what", "when", "where", "which",
    "who", "will", "with", "you", "your", "get", "much", "many", "any", "about", "after",
}


def tokenize(text: str) -> list[str]:
    """Lower-case, split on non-alphanumerics, drop stop words, light stemming."""
    out = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in _STOP:
            continue
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        out.append(tok)
    return out


@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    text: str


def load_kb(path: str | Path) -> list[Doc]:
    docs = []
    for file in sorted(Path(path).glob("*.md")):
        raw = file.read_text(encoding="utf-8").strip()
        first, _, body = raw.partition("\n")
        title = first.lstrip("# ").strip()
        docs.append(Doc(id=file.stem, title=title, text=body.strip()))
    if not docs:
        raise FileNotFoundError(f"No .md documents found in {path}")
    return docs


class BM25Index:
    def __init__(self, docs: list[Doc], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1, self.b = k1, b
        self._tfs = [Counter(tokenize(d.title + " " + d.text)) for d in docs]
        self._lens = [sum(tf.values()) for tf in self._tfs]
        self._avg = sum(self._lens) / len(self._lens)
        df: Counter[str] = Counter()
        for tf in self._tfs:
            df.update(tf.keys())
        n = len(docs)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query: str, i: int) -> float:
        tf, length = self._tfs[i], self._lens[i]
        s = 0.0
        for term in set(tokenize(query)):
            f = tf.get(term, 0)
            if not f:
                continue
            norm = f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / self._avg))
            s += self._idf[term] * norm
        return s

    def search(self, query: str, k: int = 3, min_score: float = 0.0) -> list[tuple[Doc, float]]:
        scored = [(d, self.score(query, i)) for i, d in enumerate(self.docs)]
        scored = [x for x in scored if x[1] > min_score]
        scored.sort(key=lambda x: (-x[1], x[0].id))
        return scored[:k]
