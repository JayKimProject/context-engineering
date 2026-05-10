"""
RetrievalLayer — BM25 + TF-IDF hybrid retrieval with Claude reranking.

Documents are ingested into an in-memory index (or optionally SQLite cache).
At query time, BM25 scores candidate chunks; TF-IDF merges; optional Claude
reranking promotes the most contextually relevant chunks to the top.
"""
from __future__ import annotations

import math
import os
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import anthropic


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Document:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    doc_id: str
    text: str
    score: float
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Tokeniser
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------

class BM25:
    """Okapi BM25 over a list of tokenised documents."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: list[list[str]] = []
        self._doc_ids: list[str] = []
        self._idf: dict[str, float] = {}
        self._avgdl: float = 0.0

    def add(self, doc_id: str, tokens: list[str]) -> None:
        self._docs.append(tokens)
        self._doc_ids.append(doc_id)
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        n = len(self._docs)
        if n == 0:
            return
        self._avgdl = sum(len(d) for d in self._docs) / n
        df: dict[str, int] = defaultdict(int)
        for tokens in self._docs:
            for t in set(tokens):
                df[t] += 1
        self._idf = {
            t: math.log((n - f + 0.5) / (f + 0.5) + 1)
            for t, f in df.items()
        }

    def score(self, query_tokens: list[str], doc_idx: int) -> float:
        tokens = self._docs[doc_idx]
        dl = len(tokens)
        tf_map = Counter(tokens)
        score = 0.0
        for qt in query_tokens:
            if qt not in self._idf:
                continue
            tf = tf_map.get(qt, 0)
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * dl / (self._avgdl or 1))
            score += self._idf[qt] * numerator / denominator
        return score

    def query(self, query_tokens: list[str], top_k: int = 10) -> list[tuple[str, float]]:
        scores = [
            (self._doc_ids[i], self.score(query_tokens, i))
            for i in range(len(self._docs))
        ]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


# ---------------------------------------------------------------------------
# TF-IDF (for hybrid fusion)
# ---------------------------------------------------------------------------

class TFIDF:
    """Simple TF-IDF index used for score fusion with BM25."""

    def __init__(self) -> None:
        self._docs: dict[str, list[str]] = {}
        self._idf: dict[str, float] = {}

    def add(self, doc_id: str, tokens: list[str]) -> None:
        self._docs[doc_id] = tokens
        self._rebuild_idf()

    def _rebuild_idf(self) -> None:
        n = len(self._docs)
        df: dict[str, int] = defaultdict(int)
        for tokens in self._docs.values():
            for t in set(tokens):
                df[t] += 1
        self._idf = {t: math.log((n + 1) / (f + 1)) + 1 for t, f in df.items()}

    def score(self, query_tokens: list[str], doc_id: str) -> float:
        tokens = self._docs.get(doc_id, [])
        tf_map = Counter(tokens)
        total = len(tokens) or 1
        return sum(
            (tf_map.get(qt, 0) / total) * self._idf.get(qt, 0)
            for qt in query_tokens
        )

    def query(self, query_tokens: list[str], top_k: int = 10) -> list[tuple[str, float]]:
        scores = [(doc_id, self.score(query_tokens, doc_id)) for doc_id in self._docs]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


# ---------------------------------------------------------------------------
# RetrievalLayer
# ---------------------------------------------------------------------------

_RERANK_PROMPT = """\
Given the query below, rank the following passages from most relevant (1) to
least relevant. Return ONLY a JSON array of passage indices (0-based), e.g. [2,0,1].

QUERY: {query}

PASSAGES:
{passages}

RANKING (JSON array):"""


class RetrievalLayer:
    """
    Hybrid BM25 + TF-IDF retrieval with optional Claude reranking.

    Usage:
        layer = RetrievalLayer()
        layer.ingest("doc1", "The quick brown fox...")
        chunks = await layer.retrieve("fox jumping", top_k=3, rerank=True)
        text   = layer.render(chunks)
    """

    def __init__(
        self,
        api_key: str | None = None,
        rerank_model: str = "claude-haiku-4-5-20251001",
    ) -> None:
        self._bm25 = BM25()
        self._tfidf = TFIDF()
        self._docs: dict[str, Document] = {}
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY")
        )
        self._rerank_model = rerank_model

    # ----------------------------------------------------------------- ingest

    def ingest(self, doc_id: str, text: str, metadata: dict | None = None) -> None:
        doc = Document(id=doc_id, text=text, metadata=metadata or {})
        self._docs[doc_id] = doc
        tokens = _tokenize(text)
        self._bm25.add(doc_id, tokens)
        self._tfidf.add(doc_id, tokens)

    def ingest_many(self, docs: list[tuple[str, str]]) -> None:
        for doc_id, text in docs:
            self.ingest(doc_id, text)

    # ----------------------------------------------------------------- search

    def _hybrid_search(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        q_tokens = _tokenize(query)
        bm25_results = dict(self._bm25.query(q_tokens, top_k * 2))
        tfidf_results = dict(self._tfidf.query(q_tokens, top_k * 2))

        all_ids = set(bm25_results) | set(tfidf_results)
        fused: list[tuple[str, float]] = []
        for doc_id in all_ids:
            b = bm25_results.get(doc_id, 0.0)
            t = tfidf_results.get(doc_id, 0.0)
            # Reciprocal rank fusion weights: BM25 60%, TF-IDF 40%
            fused.append((doc_id, 0.6 * b + 0.4 * t))

        fused.sort(key=lambda x: x[1], reverse=True)
        chunks = []
        for doc_id, score in fused[:top_k]:
            doc = self._docs.get(doc_id)
            if doc:
                chunks.append(RetrievedChunk(
                    doc_id=doc_id, text=doc.text, score=score, metadata=doc.metadata
                ))
        return chunks

    async def _rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if len(chunks) <= 1:
            return chunks
        passages = "\n".join(f"[{i}] {c.text[:300]}" for i, c in enumerate(chunks))
        prompt = _RERANK_PROMPT.format(query=query, passages=passages)
        response = await self._client.messages.create(
            model=self._rerank_model,
            max_tokens=128,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.content[0].text.strip()
        import json
        try:
            order = json.loads(raw)
            return [chunks[i] for i in order if 0 <= i < len(chunks)]
        except Exception:
            return chunks

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        rerank: bool = False,
    ) -> list[RetrievedChunk]:
        chunks = self._hybrid_search(query, top_k=top_k * 2 if rerank else top_k)
        if rerank and chunks:
            chunks = await self._rerank(query, chunks)
        return chunks[:top_k]

    # ----------------------------------------------------------------- render

    def render(self, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return ""
        parts = []
        for i, c in enumerate(chunks, 1):
            meta = f" [{c.metadata.get('source', c.doc_id)}]" if c.metadata or c.doc_id else ""
            parts.append(f"[{i}]{meta}\n{c.text.strip()}")
        return "\n\n".join(parts)
