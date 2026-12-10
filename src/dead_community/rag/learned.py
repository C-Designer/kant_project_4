"""게시판 학습 검색기(RAG_RETRIEVER=learned). 실험 jeongro/261208-learned-rag의 채택 설정(후보 A)을 실험 코드로 그대로 돌린다.
BM25·학습 임베딩 RRF → 학습 리랭커 → 1단계 순위와 RRF → 위 5개 조각에 앞뒤 1조각씩 붙인다. 저장소 루트에서 실행한다."""

import hashlib
import importlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from tokenizers import Tokenizer

from .learned_models import (
    CHUNK_VECTORS_NAMES,
    FROZEN_WEIGHTS_SHA256,
    OUTPUTS_DIR,
    ensure_models,
)

# 실험 폴더 이름에 '-'가 있어 import 문으로는 부를 수 없다.
EXPERIMENT_MODULE = "research.experiments.jeongro.261208-learned-rag"
rag_data = importlib.import_module(f"{EXPERIMENT_MODULE}.rag_data")
retrievers = importlib.import_module(f"{EXPERIMENT_MODULE}.retrievers")
run_rag = importlib.import_module(f"{EXPERIMENT_MODULE}.run_rag")
experiment_settings = importlib.import_module(f"{EXPERIMENT_MODULE}.settings")
luna_fallback = importlib.import_module(f"{EXPERIMENT_MODULE}.luna_fallback")

# test100 전에 동결한 후보 A다. 다른 실행으로 바꾸면 dev·test100 결과가 게시판 검색과 맞지 않는다.
ADOPTED_RUN_NAME = "tuned_hybrid_rerank_rrf_k10_w2"
EMBEDDING_DIR = "tuned/model"  # learned_models.FROZEN_WEIGHTS_SHA256의 키와 같다
RERANKER_DIR = "tuned-reranker/model"
CHUNK_VECTORS_NAME, CHUNK_FINGERPRINT_NAME = CHUNK_VECTORS_NAMES


# 서비스 ReplyModel이 쓰는 학습 검색기. 질문 하나에 지문 조각 Document 목록을 돌려준다.
# 예: ReplyModel.retrieve가 invoke로 부른다. metadata는 BM25 검색기와 같은 id(지문 ID)·title이다.
class LearnedRetriever(BaseRetriever):
    run_spec: Any
    resources: Any
    min_reranker_score: float | None = None

    # 채택 설정으로 순위를 매기고, 위 5개 조각에 앞뒤 조각을 붙여 Document로 바꾼다.
    # 예: 실험 luna_fallback.build_row와 같은 순서다. 입력 조립은 ReplyModel.pack이 한다.
    def _get_relevant_documents(self, query: str, *, run_manager) -> list[Document]:
        ranking = run_rag.retrieve(
            self.run_spec, query, self.resources, min_reranker_score=self.min_reranker_score
        )
        search_corpus = self.resources.search_corpus
        final_top_k = self.resources.settings.common["retrieval"]["final_top_k"]
        top_chunks = [
            search_corpus.chunks[scored.index] for scored in ranking[:final_top_k]
        ]
        pieces = luna_fallback.to_neighbor_chunks(
            top_chunks, search_corpus, luna_fallback.NEIGHBOR_WIDTH
        )
        return [_to_document(piece) for piece in pieces]


# 학습 검색기를 만든다. 모델이 없으면 드라이브에서 받고, 검색 모델을 미리 올린다. 실패는 예외.
# 예: .env가 RAG_RETRIEVER=learned면 ReplyModel이 처음 만들어질 때 부른다.
def load_learned_retriever(
    tokenizer: Tokenizer, outputs_dir: Path = OUTPUTS_DIR, *, min_reranker_score: float | None = None
) -> LearnedRetriever:
    try:
        ensure_models(outputs_dir)
        return _build_learned_retriever(tokenizer, outputs_dir, min_reranker_score)
    except Exception as error:
        # 모델 다운로드 오류의 메시지에는 요청 URL이 들어갈 수 있다.
        logging.getLogger("dead_community.rag").error(
            "학습 검색기를 켜지 못했다: %s", type(error).__name__
        )
        raise


# 실험 설정·조각·검색 자원을 만들고 BM25·임베딩·리랭커를 미리 올린다.
# 예: load_learned_retriever가 모델 파일을 확인한 뒤 부른다.
def _build_learned_retriever(
    tokenizer: Tokenizer, outputs_dir: Path, min_reranker_score: float | None
) -> LearnedRetriever:
    settings = _load_frozen_settings()
    run_spec = _find_adopted_run_spec(settings)
    search_corpus = rag_data.build_search_corpus(rag_data.load_corpus(), tokenizer)
    model_sources = {"reranker": (str(outputs_dir / RERANKER_DIR), None)}
    resources = run_rag.SearchResources(settings, search_corpus, model_sources, None)
    index_texts = resources.get_index_texts(run_spec.is_contextual)
    dense_key = (run_spec.embedding, run_spec.is_contextual)
    # 실험 get_dense가 조각을 다시 임베딩하지 않고 이 검색기를 쓰게 미리 넣는다.
    resources._dense_retrievers[dense_key] = _build_tuned_dense(
        settings, index_texts, outputs_dir
    )
    # 첫 질문 때 올리면 실패 원인이 load_learned_retriever에서 기록되지 않는다.
    resources.get_bm25(run_spec.is_contextual)
    resources.get_reranker()
    return LearnedRetriever(run_spec=run_spec, resources=resources, min_reranker_score=min_reranker_score)


# 실험 설정을 읽는다. 공통 설정은 줄 끝을 LF로 맞춰 sha256을 대조하고, 다르면 ValueError.
# 예: Windows 작업 트리는 config/rag-research.yaml이 CRLF라 실험 load_settings로는 멈춘다.
def _load_frozen_settings():
    experiment_config_path = experiment_settings.EXPERIMENT_CONFIG_PATH
    experiment = yaml.safe_load(experiment_config_path.read_text(encoding="utf-8"))
    common_path = Path(experiment["common_config"])
    common_bytes = common_path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(common_bytes).hexdigest() != experiment["common_config_sha256"]:
        raise ValueError(
            f"{common_path}가 실험 동결 때와 다르다(검색값이 바뀌었을 수 있다)"
        )
    common = yaml.safe_load(common_bytes.decode("utf-8"))
    return experiment_settings.ExperimentSettings(common, experiment)


# 실험 설정의 실행 목록에서 채택 실행(후보 A)을 찾는다.
# 예: config.yaml의 tuned_hybrid_rerank_rrf_k10_w2
def _find_adopted_run_spec(settings):
    run_specs = experiment_settings.list_run_specs(settings)
    return next(
        run_spec for run_spec in run_specs if run_spec.name == ADOPTED_RUN_NAME
    )


# 학습 임베딩을 올린다. 저장한 조각 임베딩이 지금 조각 글·가중치로 만든 것이면 쓰고, 아니면 새로 만들어 저장한다.
# 예: 처음 한 번은 조각 6,204개를 임베딩한다(GPU 몇 분, CPU 수십 분 추정).
def _build_tuned_dense(settings, index_texts: list[str], outputs_dir: Path):
    dense_settings = settings.common["retrieval"]["dense"]
    model = retrievers.load_embedding_model(
        str(outputs_dir / EMBEDDING_DIR),
        is_bfloat16=dense_settings["compute_dtype"] == "bfloat16",
        max_input_tokens=dense_settings["max_input_tokens"],
    )
    query_instruction = dense_settings["query_instruction"]
    batch_size = dense_settings["encode_batch_size"]
    fingerprint = _build_vectors_fingerprint(index_texts)
    chunk_vectors = _load_chunk_vectors(outputs_dir, fingerprint)
    if chunk_vectors is not None:
        return _SavedVectorsDenseRetriever(
            model, chunk_vectors, query_instruction, batch_size
        )
    print("조각 임베딩을 새로 만든다(처음 한 번, CPU면 수십 분 추정)", flush=True)
    dense = retrievers.DenseRetriever(model, index_texts, query_instruction, batch_size)
    _save_chunk_vectors(outputs_dir, dense.chunk_vectors, fingerprint)
    return dense


# 조각 임베딩을 어떤 조각 글과 가중치로 만들었는지 나타내는 해시 값.
# 예: 말뭉치·조각 규칙·모델이 바뀌면 값이 달라져 저장한 임베딩을 쓰지 않는다.
def _build_vectors_fingerprint(index_texts: list[str]) -> dict:
    index_texts_json = json.dumps(index_texts, ensure_ascii=False)
    return {
        "index_texts_sha256": hashlib.sha256(index_texts_json.encode()).hexdigest(),
        "weights_sha256": FROZEN_WEIGHTS_SHA256[EMBEDDING_DIR],
    }


# 저장한 조각 임베딩을 읽는다. 없거나 해시 값이 다르면 None.
# 예: 드라이브 zip에 든 임베딩을 받은 팀원은 다시 만들지 않는다.
def _load_chunk_vectors(outputs_dir: Path, fingerprint: dict) -> np.ndarray | None:
    vectors_path = outputs_dir / CHUNK_VECTORS_NAME
    fingerprint_path = outputs_dir / CHUNK_FINGERPRINT_NAME
    if not vectors_path.is_file() or not fingerprint_path.is_file():
        return None
    if json.loads(fingerprint_path.read_text(encoding="utf-8")) != fingerprint:
        return None
    return np.load(vectors_path)


# 조각 임베딩과 해시 값을 저장한다. 해시 값을 마지막에 써서, 덜 쓴 임베딩이 맞는 것처럼 남지 않게 한다.
# 예: _build_tuned_dense가 새로 만든 뒤.
def _save_chunk_vectors(
    outputs_dir: Path, chunk_vectors: np.ndarray, fingerprint: dict
) -> None:
    fingerprint_path = outputs_dir / CHUNK_FINGERPRINT_NAME
    # 지난 해시 값이 새로 쓰는 임베딩과 짝지어지지 않게 먼저 지운다.
    fingerprint_path.unlink(missing_ok=True)
    np.save(outputs_dir / CHUNK_VECTORS_NAME, chunk_vectors)
    fingerprint_path.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")


# 조각을 BM25 검색기(CorpusRetriever)와 같은 모양의 Document로 바꾼다.
# 예: ReplyModel.pack은 title을, 답글 출처는 id(지문 ID)를 쓴다.
def _to_document(chunk) -> Document:
    metadata = {"id": chunk.context_id, "title": chunk.title}
    return Document(page_content=chunk.text, metadata=metadata)


# 저장해 둔 조각 임베딩으로 만드는 DenseRetriever. 질문 검색(search)은 실험 그대로다.
# 예: _build_tuned_dense가 저장한 임베딩이 맞을 때.
class _SavedVectorsDenseRetriever(retrievers.DenseRetriever):
    # 실험 __init__에서 조각 임베딩 계산만 빼고 같은 값을 둔다.
    # 예: _SavedVectorsDenseRetriever(model, chunk_vectors, 지시문, 32)
    def __init__(
        self, model, chunk_vectors: np.ndarray, query_instruction: str, batch_size: int
    ):
        self.model = model
        self.query_prompt = retrievers.to_query_prompt(query_instruction)
        self.batch_size = batch_size
        self.chunk_vectors = chunk_vectors
