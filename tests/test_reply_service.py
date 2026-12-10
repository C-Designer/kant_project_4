"""ReplyModel 분리(#55) 테스트: 설정, 검색기 선택, 답글 흐름, 엔드포인트 확인. 모델·네트워크 없이 돈다."""

import json
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
import yaml
from langchain_core.documents import Document

from src.dead_community.llm.client import ChatClient
from src.dead_community.rag import bm25_retriever, learned
from src.dead_community.rag.service import ReplyModel
from src.dead_community.settings import Settings, get_settings

ENV_NAMES = ("HF_ENDPOINT_URL", "HF_TOKEN", "SERVICE_MODEL", "RAG_RETRIEVER", "RAG_MIN_RERANKER_SCORE",
             "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST",
             "DATABASE_URL", "POSTGRES_URL", "BOARD_DB", "VERCEL")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def prompt():
    return yaml.safe_load(Path("prompts/community.yaml").read_text())


# 이름·종류·모델·입력을 순서대로 기록하는 가짜 Langfuse. 예: span 순서를 HEAD와 비교할 때.
class FakeTracer:
    def __init__(self):
        self.events = []

    @contextmanager
    def start_as_current_observation(self, **fields):
        self.events.append(("enter", fields["name"], fields.get("as_type"),
                            fields.get("model"), fields.get("input")))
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
    monkeypatch.setenv("DATABASE_URL", "postgres://user:db-secret-1@host/db")
    monkeypatch.setenv("POSTGRES_URL", "postgres://user:db-secret-2@host/db")

    text = repr(Settings())

    assert "hf-secret-value" not in text
    assert "lf-secret-value" not in text
    assert "db-secret-1" not in text
    assert "db-secret-2" not in text


def test_board_database_url_prefers_database_url_over_postgres_url(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgres://primary")
    monkeypatch.setenv("POSTGRES_URL", "postgres://fallback")

    assert get_settings().board_database_url == "postgres://primary"


def test_board_database_url_falls_back_when_database_url_is_empty(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("POSTGRES_URL", "postgres://fallback")

    assert get_settings().board_database_url == "postgres://fallback"


def test_board_database_url_is_none_when_both_are_empty(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("POSTGRES_URL", "")

    assert get_settings().board_database_url is None


def test_get_settings_reads_env_at_each_call(monkeypatch):
    assert get_settings().rag_retriever == "bm25"
    monkeypatch.setenv("RAG_RETRIEVER", "learned")
    assert get_settings().rag_retriever == "learned"


def test_learned_retriever_does_not_build_bm25_index(monkeypatch, prompt):
    builds = []
    monkeypatch.setattr(bm25_retriever, "BM25Okapi", lambda *args, **kwargs: builds.append(1))
    monkeypatch.setattr(learned, "load_learned_retriever", lambda tokenizer, **options: "학습 검색기")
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
    bodies = []
    packed = []
    real_pack = model.service.pack

    def recording_pack(role, context, docs):
        result = real_pack(role, context, docs)
        packed.append(result[0])
        return result

    model.service.pack = recording_pack

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "  답이다 [S2]  "}}]}

    def post(url, **kwargs):
        body = kwargs["json"]
        bodies.append(body)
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
        ("enter", "community-reply", None, None, "짧다"),
        ("enter", "bm25", "retriever", None, "짧다 부모 댓글 원글 내용"),
        ("update", {"output": [{"id": "C1", "title": "제목1"}, {"id": "C2", "title": "제목2"}]}),
        ("exit", "bm25"),
        ("enter", "persona-reply", "generation", "qwen3-14b-base", packed[0]),
        ("update", {"output": "답이다 [S2]"}),
        ("exit", "persona-reply"),
        ("exit", "community-reply")]
    # 조립한 messages가 추적 입력과 요청 본문에 그대로 들어간다.
    assert len(packed) == 1
    assert bodies[0]["messages"] == packed[0]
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


@pytest.mark.parametrize("generated, expected", [
    ("무슨 일임? [S1] 근거가 없어 [S2].", "지금 자료로는 확인하기 어려워요."),
    ("[자료 제목](ref:S2)", "지금 자료로는 확인하기 어려워요."),
    ("ㄹㅇ. 걍 진짜 진짜 진짜 진짜 진짜 ㅋㅋㅋㅋㅋㅋ", "ㄹㅇ. 걍 진짜 ㅋㅋㅋㅋ"),
])
def test_reply_without_evidence_is_short_and_has_no_citations(stub_model, monkeypatch, generated, expected):
    stub_model.retriever.invoke = lambda query: []
    payloads = []

    def post(url, *, json, **options):
        payloads.append(json)
        return httpx.Response(200, json={"choices": [{"message": {"content": generated}}]},
                              request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    context = {"post": "원글", "target": "짧다", "parent": None, "recent": [], "_target_id": 19}

    assert stub_model("source_regular", context) == (expected, [])
    payload, = payloads
    assert payload["max_tokens"] == 64
    assert json.loads(payload["messages"][1]["content"])["evidence"] == []
    assert "[S1]" not in payload["messages"][0]["content"]
    assert "ref:" not in payload["messages"][0]["content"]
    assert "/wiki/cite/" not in payload["messages"][0]["content"]
    assert "뇌피셜" not in payload["messages"][0]["content"]


def test_reply_with_evidence_preserves_generated_citation(stub_model, monkeypatch):
    link = "/wiki/cite/19/lurker/S2"
    answer = "[소관 위원회에 먼저 회부돼요](" + link + ")."

    def post(url, **options):
        system, user = options["json"]["messages"]
        assert "문장에 들어갈 주장이나 용어" in system["content"]
        assert "[정해진 기간 안에 접수해야 함](/wiki/cite/19/lurker/S1)" in system["content"]
        assert "[접수 기한](/wiki/cite/19/lurker/S1)이 중요하다는 거임." in system["content"]
        data = json.loads(user["content"])
        assert "_target_id" not in data
        assert data["evidence"][1]["link"] == link
        assert all("id" not in source for source in data["evidence"])
        return httpx.Response(200, json={"choices": [{"message": {"content": answer}}]},
                              request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    context = {"post": "원글", "target": "절차 질문", "parent": None, "recent": [], "_target_id": 19}

    reply, sources = stub_model("lurker", context)

    assert reply == answer
    assert [(source["id"], source["cited"]) for source in sources] == [("S1", False), ("S2", True)]


def test_reply_with_hanja_is_retried_with_revised_prompt(stub_model, monkeypatch):
    reply = "[투표할 수 있어요](/wiki/cite/19/lurker/S1)."
    generated = iter(["投표할 수 있어요.", reply])
    payloads = []

    def post(url, *, json, **options):
        payloads.append(json)
        return httpx.Response(200, json={"choices": [{"message": {"content": next(generated)}}]},
                              request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    context = {"post": "원글", "target": "투표 질문", "parent": None, "recent": [], "_target_id": 19}
    result, sources = stub_model("lurker", context)

    first, retry = payloads
    assert "답글 본문과 링크 문구에 한자를 쓰지 마라" in first["messages"][0]["content"]
    assert "직전 답글에 한자가 섞였다" in retry["messages"][0]["content"]
    assert first["messages"][1] == retry["messages"][1]
    assert first["max_tokens"] == retry["max_tokens"]
    assert stub_model.retriever.queries == ["투표 질문 원글"]
    assert result == reply and sources[0]["cited"]


def test_reply_still_containing_hanja_fails_after_one_retry(stub_model, monkeypatch):
    received = []

    def post(url, *, json, **options):
        received.append(json)
        return httpx.Response(200, json={"choices": [{"message": {"content": "\U00020bb7"}}]},
                              request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    context = {"post": "원글", "target": "댓글", "parent": None, "recent": []}
    with pytest.raises(ValueError, match="still contains Hanja"):
        stub_model("lurker", context)
    assert len(received) == 2


@pytest.mark.parametrize("target, expected_query", [
    ("하나 둘 셋 넷 다섯", "하나 둘 셋 넷 다섯 부모 댓글 원글 내용"),  # 5단어: 부모·원글을 붙인다
    ("하나 둘 셋 넷 다섯 여섯", "하나 둘 셋 넷 다섯 여섯"),  # 6단어: 댓글만 쓴다
])
def test_query_adds_parent_and_post_only_for_short_target(stub_model, target, expected_query):
    stub_model("dry_joker", {"post": "원글 내용", "target": target, "parent": "부모 댓글", "recent": []})

    assert stub_model.retriever.queries == [expected_query]


class LangfuseStub(FakeTracer):
    instances = []

    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        LangfuseStub.instances.append(self)


@pytest.mark.parametrize("host, expected_base_url", [("https://langfuse.test", "https://langfuse.test"), ("", None)])
def test_reply_model_builds_tracer_from_langfuse_settings(monkeypatch, prompt, host, expected_base_url):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    monkeypatch.setenv("LANGFUSE_HOST", host)
    monkeypatch.setattr("langfuse.Langfuse", LangfuseStub)
    LangfuseStub.instances.clear()

    model = ReplyModel(prompt)

    assert LangfuseStub.instances == [model.tracer]
    assert model.tracer.kwargs == {"base_url": expected_base_url}


def test_reply_model_has_no_tracer_without_langfuse_keys(prompt):
    assert ReplyModel(prompt).tracer is None


def _chat_client_with_reply(monkeypatch, content=None, error=None):
    monkeypatch.setenv("HF_ENDPOINT_URL", "https://endpoint.test/")
    monkeypatch.setenv("HF_TOKEN", "token")

    class Response:
        def raise_for_status(self):
            if error:
                raise error

        def json(self):
            return {"choices": [{"message": {"content": content}}]}

    monkeypatch.setattr(httpx, "post", lambda url, **kwargs: Response())
    config = yaml.safe_load(Path("config/generation.yaml").read_text())
    return ChatClient("model", config)


def test_chat_client_rejects_whitespace_only_reply(monkeypatch):
    client = _chat_client_with_reply(monkeypatch, content="  \n ")

    with pytest.raises(ValueError, match="Empty model reply"):
        client.complete([{"role": "user", "content": "x"}])


def test_chat_client_propagates_http_status_error(monkeypatch):
    error = httpx.HTTPStatusError("503", request=httpx.Request("POST", "https://endpoint.test/"),
                                  response=httpx.Response(503))
    client = _chat_client_with_reply(monkeypatch, content="답", error=error)

    with pytest.raises(httpx.HTTPStatusError):
        client.complete([{"role": "user", "content": "x"}])
