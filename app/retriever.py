"""Lightweight keyword (BM25) retriever.

DeepSeek has no embeddings endpoint, and local embedding models (torch,
sentence-transformers) are far too large for a Vercel function. BM25 is pure
Python, needs no API calls, and works well for document Q&A. Swap this class
for a vector store retriever if you later add an embeddings provider.
"""

from __future__ import annotations

import math
import re

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have how i in is it its of on or "
    "that the this to was what when where which who why will with you your "
    "do does did can could should would me my we our they them".split()
)


class _LuceneBM25(BM25Okapi):
    """BM25 with Lucene's always-positive IDF.

    The classic Okapi IDF is zero or negative for terms that appear in half or
    more of the chunks, so tiny knowledge bases (a few chunks) return nothing.
    """

    def _calc_idf(self, nd):
        self.idf = {
            word: math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
            for word, freq in nd.items()
        }


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class BM25DocRetriever(BaseRetriever):
    """BM25 over a list of Documents."""

    docs: list[Document]
    k: int = 4
    _bm25: BM25Okapi | None = None

    def model_post_init(self, __context) -> None:
        corpus = [tokenize(d.page_content) for d in self.docs]
        self._bm25 = _LuceneBM25(corpus) if corpus else None

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        if not self._bm25 or not (tokens := tokenize(query)):
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        return [self.docs[i] for i in ranked[: self.k] if scores[i] > 0]
