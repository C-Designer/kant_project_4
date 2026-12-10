"""Ground community replies in the same BM25 corpus as the development run."""
from functools import lru_cache
from pathlib import Path

import yaml

from ..corpus.tokenizer import ServiceTokenizer
from ..llm.client import ChatClient
from ..prompting.packer import ContextPacker
from ..replies.service import ReplyService
from ..settings import get_settings
from .bm25_retriever import CorpusRetriever  # noqa: F401  옛 import 경로(rag.service.CorpusRetriever) 유지용
from .pipeline import build_retriever


class ReplyModel:
    """앱·tasks.py·동결 실험이 쓰는 호환 껍데기. 실제 흐름은 ReplyService가 맡는다."""

    def __init__(self, prompt):
        settings = get_settings()
        self.prompt = prompt
        self.config = yaml.safe_load(Path("config/generation.yaml").read_text())
        self.budget = self.config["service_context"]
        self.model = settings.service_model
        self.inputs = ServiceTokenizer()
        # Same input/output budget the team's SFT comparison evaluates with (config/generation.yaml).
        self.inputs.cap = self.budget["max_input_tokens"]
        # .env의 RAG_RETRIEVER=learned면 학습한 임베딩·리랭커 검색으로 바꾼다(README 7절).
        self.retriever_name, self.retriever = build_retriever(settings, self.inputs.tokenizer)
        tracer = None
        if settings.langfuse_configured:
            from langfuse import Langfuse
            tracer = Langfuse(base_url=settings.langfuse_host or None)
        self.service = ReplyService(self.retrieve, self.pack, ChatClient(self.model, self.config),
                                    tracer, self.retriever_name, self.model,
                                    personas=self.prompt.get("personas"))

    @property
    def tracer(self):
        return self.service.tracer

    @tracer.setter
    def tracer(self, value):
        self.service.tracer = value

    @lru_cache(maxsize=32)
    def retrieve(self, query):
        return self.retriever.invoke(query)

    def pack(self, role, context, docs):
        # 동결 실험이 다른 객체를 self로 넘기므로 self.prompt와 self.inputs만 쓴다.
        return ContextPacker(self.prompt, self.inputs.length, self.inputs.cap).pack(role, context, docs)

    def observe(self, **fields):
        return self.service.observe(**fields)

    def __call__(self, role, context):
        return self.service(role, context)
