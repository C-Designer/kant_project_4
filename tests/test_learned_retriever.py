"""게시판 학습 검색기 연결(learned.py, ReplyModel의 RAG_RETRIEVER) 테스트. 모델 없이 돈다.
실제 검색 결과가 실험 기록과 같은지는 GPU 점검으로 따로 본다. Windows에서는 python -X utf8 -m pytest로 돌린다."""

import logging
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import yaml

from src.dead_community.rag import learned
from src.dead_community.rag.learned_models import ModelFileError
from src.dead_community.rag.service import ReplyModel

Chunk = learned.rag_data.Chunk
SearchCorpus = learned.rag_data.SearchCorpus
ScoredChunk = learned.retrievers.ScoredChunk


# 받은 글을 기록하고 글마다 같은 벡터를 돌려주는 가짜 임베딩 모델.
# 예: 조각 임베딩을 새로 만들었는지 셀 때.
class FakeEmbeddingModel:
    # 아직 아무 글도 임베딩하지 않은 상태로 시작한다.
    # 예: 테스트마다 새로 만든다.
    def __init__(self):
        self.encoded_texts = []

    # SentenceTransformer.encode처럼 글 목록을 벡터 묶음으로 바꾼다.
    # 예: DenseRetriever가 조각과 질문을 임베딩할 때.
    def encode(self, texts: list[str], **encode_options) -> np.ndarray:
        self.encoded_texts.extend(texts)
        return np.ones((len(texts), 2), dtype=np.float32)


# 실험 설정이 common_bytes를 공통 설정으로 읽게 바꾼다. 나머지 실험 설정은 진짜 값이다.
# 예: 줄 끝이 CRLF인 공통 설정을 읽어 보게 할 때.
def use_common_config(tmp_path, monkeypatch, common_bytes: bytes) -> None:
    experiment_config_path = learned.experiment_settings.EXPERIMENT_CONFIG_PATH
    experiment = yaml.safe_load(experiment_config_path.read_text(encoding="utf-8"))
    common_path = tmp_path / "rag-research.yaml"
    common_path.write_bytes(common_bytes)
    experiment["common_config"] = str(common_path)
    test_config_path = tmp_path / "config.yaml"
    test_config_path.write_text(yaml.safe_dump(experiment), encoding="utf-8")
    monkeypatch.setattr(
        learned.experiment_settings, "EXPERIMENT_CONFIG_PATH", test_config_path
    )


# 저장소의 공통 설정을 줄 끝 LF로 읽는다. 동결 sha256은 이 내용의 값이다.
# 예: 테스트가 CRLF로 바꾸거나 값 하나를 바꿔 쓸 원본.
def read_lf_common_config() -> bytes:
    return Path("config/rag-research.yaml").read_bytes().replace(b"\r\n", b"\n")


# 지문 하나를 조각 count개로 만든다. 조각 글은 "a0 ", "a1 "처럼 지문 ID 소문자와 번호다.
# 예: 앞뒤 조각을 붙인 결과를 글자로 바로 확인할 때.
def build_context_chunks(context_id: str, count: int) -> list:
    return [
        Chunk(
            chunk_id=f"{context_id}#{i}",
            context_id=context_id,
            doc_id=f"doc-{context_id}",
            title=f"제목 {context_id}",
            text=f"{context_id.lower()}{i} ",
            start=3 * i,
        )
        for i in range(count)
    ]


# ---------------------------------------------------------------- 실험 설정


def test_frozen_settings_load_when_common_config_has_crlf_line_endings(
    tmp_path, monkeypatch
):
    crlf_common_bytes = read_lf_common_config().replace(b"\n", b"\r\n")
    use_common_config(tmp_path, monkeypatch, crlf_common_bytes)

    settings = learned._load_frozen_settings()

    assert settings.common["retrieval"]["final_top_k"] == 5


def test_frozen_settings_refuse_common_config_with_changed_search_value(
    tmp_path, monkeypatch
):
    changed_common_bytes = read_lf_common_config().replace(
        b"final_top_k: 5", b"final_top_k: 6"
    )
    use_common_config(tmp_path, monkeypatch, changed_common_bytes)

    with pytest.raises(ValueError, match="동결"):
        learned._load_frozen_settings()


# ---------------------------------------------------------------- 조각 임베딩 저장


def test_chunk_vectors_are_made_once_and_reused_until_index_texts_change(
    tmp_path, monkeypatch
):
    (tmp_path / "tuned").mkdir()
    fake_model = FakeEmbeddingModel()
    monkeypatch.setattr(
        learned.retrievers,
        "load_embedding_model",
        lambda *model_args, **model_options: fake_model,
    )
    settings = learned._load_frozen_settings()

    learned._build_tuned_dense(settings, ["조각 가", "조각 나"], tmp_path)
    saved_dense = learned._build_tuned_dense(settings, ["조각 가", "조각 나"], tmp_path)
    learned._build_tuned_dense(settings, ["조각 가", "조각 다"], tmp_path)

    assert fake_model.encoded_texts == ["조각 가", "조각 나", "조각 가", "조각 다"]
    assert [scored.index for scored in saved_dense.search("질문", 2)] == [0, 1]


# ---------------------------------------------------------------- 검색 결과


def test_learned_retriever_returns_top_chunks_with_neighbors_as_documents(monkeypatch):
    context_a = build_context_chunks("A", 4)
    context_b = build_context_chunks("B", 2)
    chunks_by_context = {"A": context_a, "B": context_b}
    search_corpus = SearchCorpus(context_a + context_b, {}, chunks_by_context)
    # 순위: A#2, B#0, A#0. 위 2개만 넣으니 A#0은 빠진다.
    ranking = [ScoredChunk(2, 0.9), ScoredChunk(4, 0.8), ScoredChunk(0, 0.7)]
    monkeypatch.setattr(
        learned.run_rag, "retrieve", lambda run_spec, query, resources, **options: ranking
    )
    settings = SimpleNamespace(common={"retrieval": {"final_top_k": 2}})
    resources = SimpleNamespace(search_corpus=search_corpus, settings=settings)
    retriever = learned.LearnedRetriever(run_spec=None, resources=resources)

    documents = retriever.invoke("질문")

    assert [(doc.metadata, doc.page_content) for doc in documents] == [
        ({"id": "A", "title": "제목 A"}, "a1 a2 a3 "),
        ({"id": "B", "title": "제목 B"}, "b0 b1 "),
    ]


def test_minimum_reranker_score_filters_fused_ranking():
    settings = learned._load_frozen_settings()
    run_spec = learned._find_adopted_run_spec(settings)
    searcher = SimpleNamespace(search=lambda query, depth: [ScoredChunk(0, 1), ScoredChunk(1, 0.8)])
    reranker = SimpleNamespace(
        rerank=lambda query, candidates, texts: [ScoredChunk(1, 0.5), ScoredChunk(0, 0.49)]
    )
    resources = SimpleNamespace(
        settings=settings,
        get_bm25=lambda contextual: searcher,
        get_dense=lambda embedding, contextual: searcher,
        get_index_texts=lambda contextual: ["문서 0", "문서 1"],
        get_reranker=lambda: reranker,
    )

    assert [c.index for c in learned.run_rag.retrieve(run_spec, "질문", resources)] == [0, 1]
    assert [c.index for c in learned.run_rag.retrieve(
        run_spec, "질문", resources, min_reranker_score=0.5
    )] == [1]
    assert learned.run_rag.retrieve(run_spec, "질문", resources, min_reranker_score=0.6) == []


# ---------------------------------------------------------------- 게시판 스위치


def test_learned_retriever_logs_safe_startup_error_and_reraises(monkeypatch, caplog):
    url = "https://drive.google.com/uc?id=private-id&confirm=private-token"
    request = httpx.Request("GET", url)

    def ensure_models(outputs_dir):
        try:
            httpx.Response(404, request=request).raise_for_status()
        except httpx.HTTPStatusError as error:
            raise ModelFileError(f"다운로드 실패: {error}") from error

    monkeypatch.setattr(learned, "ensure_models", ensure_models)

    with pytest.raises(ModelFileError, match="private-token"):
        learned.load_learned_retriever(tokenizer=None)

    records = [record for record in caplog.records if record.name == "dead_community.rag"]
    record, = records
    assert record.levelno == logging.ERROR
    assert record.getMessage() == "학습 검색기를 켜지 못했다: ModelFileError"
    assert record.args == ("ModelFileError",)
    assert record.exc_info is None


def test_reply_model_switches_to_learned_retriever_when_env_says_learned(monkeypatch):
    monkeypatch.setenv("RAG_RETRIEVER", "learned")
    monkeypatch.setenv("RAG_MIN_RERANKER_SCORE", "0.7")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.setattr(learned, "load_learned_retriever",
                        lambda tokenizer, *, min_reranker_score: ("학습 검색기", min_reranker_score))

    reply_model = ReplyModel(prompt={})

    assert reply_model.retriever_name == "learned"
    assert reply_model.retriever == ("학습 검색기", 0.7)


def test_reply_model_refuses_unknown_retriever_name(monkeypatch):
    monkeypatch.setenv("RAG_RETRIEVER", "leaned")

    with pytest.raises(ValueError, match="bm25 or learned"):
        ReplyModel(prompt={})
