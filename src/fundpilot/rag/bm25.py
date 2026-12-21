"""Financial bilingual tokenizer and lightweight BM25Okapi sparse retriever."""

from __future__ import annotations

import math
import re
from collections import Counter

_EN_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9.\-_%^]*", re.IGNORECASE)
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

_STOPWORDS = frozenset(
    {
        "the",
        "is",
        "are",
        "was",
        "were",
        "a",
        "an",
        "of",
        "to",
        "in",
        "on",
        "for",
        "and",
        "or",
        "with",
        "by",
        "at",
        "from",
        "this",
        "that",
        "的",
        "了",
        "是",
        "在",
        "和",
        "与",
        "吗",
        "呢",
        "啊",
    }
)


def tokenize_financial(text: str) -> list[str]:
    """Tokenize mixed Chinese/English financial text while preserving tickers & metrics.

    - English/numeric tokens keep dots/hyphens/percentages (e.g. 'bp.l', 'btc-usd', '0.07%', 's&p').
    - Chinese runs emit both unigrams and bigrams for accurate partial and phrase matching.
    """
    if not text:
        return []
    lower = text.lower()
    tokens: list[str] = []

    for match in _EN_TOKEN_RE.findall(lower):
        cleaned = match.strip(".-_")
        if cleaned and cleaned not in _STOPWORDS:
            tokens.append(cleaned)
            # Also index base ticker without exchange suffix (e.g. 'vuag.l' -> 'vuag')
            if "." in cleaned and not cleaned.replace(".", "").isdigit():
                base = cleaned.split(".", 1)[0]
                if base and base not in _STOPWORDS:
                    tokens.append(base)

    for run in _CJK_RUN_RE.findall(lower):
        for ch in run:
            if ch not in _STOPWORDS:
                tokens.append(ch)
        for i in range(len(run) - 1):
            bigram = run[i : i + 2]
            if bigram not in _STOPWORDS:
                tokens.append(bigram)

    return tokens


class BM25Index:
    """In-memory BM25Okapi inverted index tuned for short financial chunks."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._avgdl: float = 0.0
        self._idf: dict[str, float] = {}
        self._corpus_size: int = 0

    def fit(self, texts: list[str]) -> None:
        self._doc_freqs = []
        self._doc_lens = []
        df: Counter[str] = Counter()

        for text in texts:
            toks = tokenize_financial(text)
            tf = Counter(toks)
            self._doc_freqs.append(tf)
            self._doc_lens.append(len(toks))
            for term in tf:
                df[term] += 1

        self._corpus_size = len(texts)
        self._avgdl = (sum(self._doc_lens) / self._corpus_size) if self._corpus_size else 0.0
        self._idf = {
            term: math.log(1.0 + (self._corpus_size - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> list[float]:
        if not self._corpus_size:
            return []
        q_tokens = tokenize_financial(query)
        if not q_tokens:
            return [0.0] * self._corpus_size

        scores = [0.0] * self._corpus_size
        avgdl = self._avgdl or 1.0

        for idx, tf in enumerate(self._doc_freqs):
            dl = self._doc_lens[idx]
            denom_norm = self.k1 * (1.0 - self.b + self.b * dl / avgdl)
            total = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                total += idf * (freq * (self.k1 + 1.0)) / (freq + denom_norm)
            scores[idx] = total
        return scores
