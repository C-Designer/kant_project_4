"""말뭉치 BM25 검색기. langchain·rank_bm25가 필요하므로 단어 분석기(bm25.py)와 파일을 나눴다."""
from typing import Any

import numpy as np
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi

from ..corpus.chunking import chunks
from ..corpus.loading import DATA, read_rows
from .bm25 import terms


class CorpusRetriever(BaseRetriever):
    documents: list[Document]
    index: Any

    def _get_relevant_documents(self, query, *, run_manager):
        scores = self.index.get_scores(terms(query))
        indices = np.argsort(-scores, kind="stable")[:20]
        return [self.documents[i] for i in indices if scores[i] > 0][:5]


def build_bm25_retriever(tokenizer):
    """말뭉치를 조각내 BM25 색인을 만든다."""
    documents = []
    for row in read_rows(DATA / "corpus.jsonl"):
        for text in chunks(row["context"], tokenizer):
            if text.strip():
                documents.append(Document(page_content=text, metadata={
                    "id": row["context_id"], "title": row["doc_title"]}))
    return CorpusRetriever(documents=documents, index=BM25Okapi([
        terms(d.metadata["title"] + " " + d.page_content) for d in documents]))
