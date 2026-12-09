"""Ground community replies in the same BM25 corpus as the development run."""
import json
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
        persona = self.prompt["personas"][role]
        system = "\n".join((self.prompt["system"], "가상 정치 성향: " + persona["orientation"], persona["instruction"],
                            "말투 예시(현재 대화와 무관): " + persona["example"],
                            self.prompt["output_check"]))
        data = dict(context, recent=list(context["recent"]), evidence=[])

        def messages():
            return [{"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]

        def fits():
            return self.inputs.length(messages()) <= self.inputs.cap

        # Leave space for a retrieved passage; trim peripheral context first.
        while data["recent"] and self.inputs.length(messages()) > self.inputs.cap - 450:
            data["recent"].pop(0)
        for key in ("post", "parent", "target"):
            while data[key] and len(data[key]) > 120 and self.inputs.length(messages()) > self.inputs.cap - 450:
                text = data[key]
                keep = len(text) // 3
                data[key] = text[:keep] + "…" + text[-keep:]
        for doc in docs:
            snippet = dict(id=f"S{len(data['evidence']) + 1}", title=doc.metadata["title"], text=doc.page_content)
            data["evidence"].append(snippet)
            if fits():
                continue
            lo, hi = 0, len(doc.page_content)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                snippet["text"] = doc.page_content[:mid]
                if fits():
                    lo = mid
                else:
                    hi = mid - 1
            snippet["text"] = doc.page_content[:lo]
            if not snippet["text"].strip():
                data["evidence"].pop()
            break
        if not fits():
            raise ValueError("Input exceeds the model budget")
        return messages(), data["evidence"]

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
