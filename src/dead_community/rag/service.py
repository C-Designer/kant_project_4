"""Ground community replies in the same BM25 corpus as the development run."""
import os
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import yaml
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi

from ..corpus.chunking import chunks
from ..corpus.loading import DATA, read_rows
from ..corpus.tokenizer import ServiceTokenizer
from ..prompting.packer import ContextPacker
from .bm25 import terms


class CorpusRetriever(BaseRetriever):
    documents: list[Document]
    index: Any

    def _get_relevant_documents(self, query, *, run_manager):
        scores = self.index.get_scores(terms(query))
        indices = np.argsort(-scores, kind="stable")[:20]
        return [self.documents[i] for i in indices if scores[i] > 0][:5]


class ReplyModel:
    def __init__(self, prompt):
        self.prompt = prompt
        self.config = yaml.safe_load(Path("config/generation.yaml").read_text())
        self.budget = self.config["service_context"]
        self.model = os.getenv("SERVICE_MODEL") or "qwen3-14b-base"
        self.inputs = ServiceTokenizer()
        # Same input/output budget the team's SFT comparison evaluates with (config/generation.yaml).
        self.inputs.cap = self.budget["max_input_tokens"]
        documents = []
        for row in read_rows(DATA / "corpus.jsonl"):
            for text in chunks(row["context"], self.inputs.tokenizer):
                if text.strip():
                    documents.append(Document(page_content=text, metadata={
                        "id": row["context_id"], "title": row["doc_title"]}))
        self.retriever = CorpusRetriever(documents=documents, index=BM25Okapi([
            terms(d.metadata["title"] + " " + d.page_content) for d in documents]))
        # .env의 RAG_RETRIEVER=learned면 학습한 임베딩·리랭커 검색으로 바꾼다(README 7절).
        self.retriever_name = os.getenv("RAG_RETRIEVER") or "bm25"
        if self.retriever_name not in ("bm25", "learned"):
            raise ValueError("RAG_RETRIEVER must be bm25 or learned")
        if self.retriever_name == "learned":
            from .learned import load_learned_retriever
            self.retriever = load_learned_retriever(self.inputs.tokenizer)
        self.tracer = None
        if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
            from langfuse import Langfuse
            self.tracer = Langfuse(base_url=os.getenv("LANGFUSE_HOST") or None)

    @lru_cache(maxsize=32)
    def retrieve(self, query):
        return self.retriever.invoke(query)

    def pack(self, role, context, docs):
        # 동결 실험이 다른 객체를 self로 넘기므로 self.prompt와 self.inputs만 쓴다.
        return ContextPacker(self.prompt, self.inputs.length, self.inputs.cap).pack(role, context, docs)

    def observe(self, **fields):
        return self.tracer.start_as_current_observation(**fields) if self.tracer else nullcontext()

    def __call__(self, role, context):
        url, token = os.getenv("HF_ENDPOINT_URL"), os.getenv("HF_TOKEN")
        if not url or not token:
            raise RuntimeError("Endpoint configuration missing")
        query = context["target"]
        if len(query.split()) < 6:
            query = " ".join(dict.fromkeys(s for s in (query, context["parent"], context["post"]) if s))
        with self.observe(name="community-reply", input=context["target"]):
            with self.observe(name=self.retriever_name, as_type="retriever", input=query) as span:
                docs = self.retrieve(query)
                if span:
                    span.update(output=[d.metadata for d in docs])
            messages, evidence = self.pack(role, context, docs)
            with self.observe(name="persona-reply", as_type="generation", model=self.model, input=messages) as gen:
                response = httpx.post(url.rstrip("/") + "/v1/chat/completions",
                    headers={"Authorization": "Bearer " + token}, timeout=120,
                    json={"model": self.model, "messages": messages, "chat_template_kwargs": {"enable_thinking": False},
                          "temperature": self.config["temperature"], "top_p": self.config["top_p"],
                          "seed": self.config["seed"], "max_tokens": self.budget["max_new_tokens"]})
                response.raise_for_status()
                answer = response.json()["choices"][0]["message"]["content"].strip()
                if not answer:
                    raise ValueError("Empty model reply")
                if gen:
                    gen.update(output=answer)
        sources = [dict(e, context_id=doc.metadata["id"], cited="[" + e["id"] + "]" in answer)
                   for e, doc in zip(evidence, docs)]
        return answer, sources
