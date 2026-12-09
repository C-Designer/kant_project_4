"""ReplyModel 분리(#55) 테스트: 설정, 검색기 선택, 답글 흐름, 엔드포인트 확인. 모델·네트워크 없이 돈다."""

from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
import yaml
from langchain_core.documents import Document

from src.dead_community.rag import bm25, learned
from src.dead_community.rag.service import ReplyModel
from src.dead_community.settings import Settings, get_settings

ENV_NAMES = ("HF_ENDPOINT_URL", "HF_TOKEN", "SERVICE_MODEL", "RAG_RETRIEVER",
             "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def prompt():
    return yaml.safe_load(Path("prompts/community.yaml").read_text())


# 이름·종류·입력을 순서대로 기록하는 가짜 Langfuse. 예: span 순서를 HEAD와 비교할 때.
class FakeTracer:
    def __init__(self):
        self.events = []

    @contextmanager
    def start_as_current_observation(self, **fields):
        # generation의 input(messages)은 길어서 이름만 남긴다.
        shown = None if fields.get("as_type") == "generation" else fields.get("input")
        self.events.append(("enter", fields["name"], fields.get("as_type"), shown))
        yield self
        self.events.append(("exit", fields["name"]))

    def update(self, **fields):
        self.events.append(("update", fields))


class StubRetriever:
    def __init__(self):
        self.queries = []

    def invoke(self, query):
        self.queries.append(query)
        return [Document(page_content="본문1", metadata={"id": "C1", "title": "제목1"}),
                Document(page_content="본문2", metadata={"id": "C2", "title": "제목2"})]


def test_empty_env_values_count_as_unset(monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT_URL", "")
    monkeypatch.setenv("SERVICE_MODEL", "")
    monkeypatch.setenv("RAG_RETRIEVER", "")

    settings = get_settings()

    assert settings.hf_endpoint_url is None
    assert settings.service_model == "qwen3-14b-base"
    assert settings.rag_retriever == "bm25"
    assert not settings.endpoint_configured


def test_secrets_are_not_in_settings_repr(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf-secret-value")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "lf-secret-value")

    text = repr(Settings())

    assert "hf-secret-value" not in text
    assert "lf-secret-value" not in text


def test_get_settings_reads_env_at_each_call(monkeypatch):
    assert get_settings().rag_retriever == "bm25"
    monkeypatch.setenv("RAG_RETRIEVER", "learned")
    assert get_settings().rag_retriever == "learned"


def test_learned_retriever_does_not_build_bm25_index(monkeypatch, prompt):
    builds = []
    monkeypatch.setattr(bm25, "BM25Okapi", lambda *args, **kwargs: builds.append(1))
    monkeypatch.setattr(learned, "load_learned_retriever", lambda tokenizer: "학습 검색기")
    monkeypatch.setenv("RAG_RETRIEVER", "learned")

    model = ReplyModel(prompt)

    assert model.retriever == "학습 검색기"
    assert builds == []


def test_reply_model_flow_matches_recorded_head_behavior(monkeypatch, prompt):
    # 기대값은 #55 이전 ReplyModel(572861f)로 같은 입력을 돌려 얻었다.
    monkeypatch.setenv("HF_ENDPOINT_URL", "https://endpoint.test/")
    monkeypatch.setenv("HF_TOKEN", "token")
    model = ReplyModel(prompt)
    model.tracer = FakeTracer()
    model.retriever = StubRetriever()
    posts = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "  답이다 [S2]  "}}]}

    def post(url, **kwargs):
        body = kwargs["json"]
        posts.append((url, kwargs["headers"], kwargs["timeout"], list(body),
                      {k: v for k, v in body.items() if k != "messages"}))
        return Response()

    monkeypatch.setattr(httpx, "post", post)
    context = {"post": "원글 내용", "target": "짧다", "parent": "부모 댓글", "recent": ["a"]}

    answer, sources = model("dry_joker", context)

    assert answer == "답이다 [S2]"
    assert sources == [
        {"id": "S1", "title": "제목1", "text": "본문1", "context_id": "C1", "cited": False},
        {"id": "S2", "title": "제목2", "text": "본문2", "context_id": "C2", "cited": True}]
    assert model.retriever.queries == ["짧다 부모 댓글 원글 내용"]
    assert model.tracer.events == [
        ("enter", "community-reply", None, "짧다"),
        ("enter", "bm25", "retriever", "짧다 부모 댓글 원글 내용"),
        ("update", {"output": [{"id": "C1", "title": "제목1"}, {"id": "C2", "title": "제목2"}]}),
        ("exit", "bm25"),
        ("enter", "persona-reply", "generation", None),
        ("update", {"output": "답이다 [S2]"}),
        ("exit", "persona-reply"),
        ("exit", "community-reply")]
    assert posts == [(
        "https://endpoint.test/v1/chat/completions", {"Authorization": "Bearer token"}, 120,
        ["model", "messages", "chat_template_kwargs", "temperature", "top_p", "seed", "max_tokens"],
        {"model": "qwen3-14b-base", "chat_template_kwargs": {"enable_thinking": False},
         "temperature": 0.0, "top_p": 1.0, "seed": 42, "max_tokens": 512})]


def test_missing_endpoint_raises_before_retrieval_or_spans(prompt):
    model = ReplyModel(prompt)
    model.tracer = FakeTracer()
    model.retriever = StubRetriever()

    with pytest.raises(RuntimeError, match="Endpoint configuration missing"):
        model("dry_joker", {"post": "글", "target": "댓글", "parent": None, "recent": []})

    assert model.retriever.queries == []
    assert model.tracer.events == []


@pytest.fixture
def stub_model(monkeypatch, prompt):
    # 엔드포인트·네트워크를 가짜로 둔 ReplyModel. 검색어는 model.retriever.queries에 쌓인다.
    monkeypatch.setenv("HF_ENDPOINT_URL", "https://endpoint.test/")
    monkeypatch.setenv("HF_TOKEN", "token")

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "답"}}]}

    monkeypatch.setattr(httpx, "post", lambda url, **kwargs: Response())
    model = ReplyModel(prompt)
    model.retriever = StubRetriever()
    return model


def test_same_query_is_retrieved_once_through_reply_model_cache(stub_model):
    context = {"post": "원글", "target": "짧다", "parent": None, "recent": []}

    stub_model("dry_joker", context)
    stub_model("dry_joker", context)

    assert stub_model.retriever.queries == ["짧다 원글"]


@pytest.mark.parametrize("target, expected_query", [
    ("하나 둘 셋 넷 다섯", "하나 둘 셋 넷 다섯 부모 댓글 원글 내용"),  # 5단어: 부모·원글을 붙인다
    ("하나 둘 셋 넷 다섯 여섯", "하나 둘 셋 넷 다섯 여섯"),  # 6단어: 댓글만 쓴다
])
def test_query_adds_parent_and_post_only_for_short_target(stub_model, target, expected_query):
    stub_model("dry_joker", {"post": "원글 내용", "target": target, "parent": "부모 댓글", "recent": []})

    assert stub_model.retriever.queries == [expected_query]
