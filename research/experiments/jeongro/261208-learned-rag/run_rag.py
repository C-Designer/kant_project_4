"""공통 기준 5개와 내 조정 실행을 dev(필요하면 홀드아웃까지)에서 돌려 문항별 입력·지표와 요약표를 남긴다. final은 열지 않는다.
주지표(근거 충분 O/X)는 팀 판정기가 문항별 파일의 packed 칸을 읽어 매긴다. 여기서는 Hit·입력 ID Hit·대리 지표·지연을 잰다."""

import argparse
import gc
import hashlib
import json
import platform
import subprocess
import time
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import numpy as np

from research.evaluation import community_inputs
from research.evaluation.run_dev import Inputs
from scripts.freeze_splits import DATA, read_rows

from . import rag_data as rag_data_module
from .rag_data import (
    Question,
    SearchCorpus,
    build_index_texts,
    build_search_corpus,
    find_answer_chunk,
    load_corpus,
    load_questions,
    split_train_documents,
)
from .retrievers import (
    Bm25Retriever,
    DenseRetriever,
    Qwen3Reranker,
    ScoredChunk,
    fuse_by_rrf,
    load_embedding_model,
)
from .service_packing import (
    PackedInput,
    ServicePacker,
    is_answer_packed,
    is_answer_text_anywhere,
    is_context_packed,
)
from .settings import (
    EmbeddingVariant,
    ExperimentSettings,
    RetrieveMethod,
    RunSpec,
    list_run_specs,
    load_settings,
)

WARMUP_QUERY_COUNT = 3  # 색인·모델을 올리고 첫 호출의 준비 시간을 지연에서 뺀다
TECHNICAL_ERROR_LIMIT = (
    10  # 한 실행에서 이만큼 실패하면 멈춘다(설정이 잘못됐을 가능성이 크다)
)
PACKAGE_NAMES = ("torch", "transformers", "sentence-transformers", "rank-bm25", "numpy")


# 평가할 문항 하나와 그 문항의 페르소나.
# 예: dev 문항은 팀 배정표, 홀드아웃 문항은 같은 assign()으로 정한 페르소나를 쓴다.
@dataclass(frozen=True)
class EvaluationTarget:
    set_name: str
    question: Question
    persona: str


# 실행에 필요한 색인·모델을 처음 쓸 때 한 번만 만든다.
# 예: bm25·hybrid 실행이 같은 BM25 색인을, dense·hybrid가 같은 임베딩 색인을 같이 쓴다.
class SearchResources:
    # 말뭉치와 모델 위치(이름 또는 폴더, 리비전)를 받아 둔다. 실제 로딩은 get_ 함수가 처음 불릴 때다.
    # 예: SearchResources(settings, search_corpus, model_sources, chunk_contexts)
    def __init__(
        self,
        settings: ExperimentSettings,
        search_corpus: SearchCorpus,
        model_sources: dict,
        chunk_contexts: dict[str, str] | None,
    ):
        self.settings = settings
        self.search_corpus = search_corpus
        self.model_sources = model_sources
        self.chunk_contexts = chunk_contexts
        self._index_texts: dict[bool, list[str]] = {}
        self._bm25_retrievers: dict[bool, Bm25Retriever] = {}
        self._dense_retrievers: dict[tuple, DenseRetriever] = {}
        self._reranker: Qwen3Reranker | None = None
        self._chunk_index_by_id: dict[str, int] | None = None

    # 조각 ID → 조각 번호 표를 돌려준다(처음 한 번 만든다).
    # 예: 결과 파일의 순위를 조각 번호로 되돌릴 때(fuse_runs.py).
    def get_chunk_index_by_id(self) -> dict[str, int]:
        if self._chunk_index_by_id is None:
            chunks = self.search_corpus.chunks
            self._chunk_index_by_id = {c.chunk_id: i for i, c in enumerate(chunks)}
        return self._chunk_index_by_id

    # 색인용 글(제목 본문, 또는 제목 맥락문장 본문)을 돌려준다.
    # 예: BM25·임베딩 색인과 리랭커가 같은 글을 보게 할 때.
    def get_index_texts(self, is_contextual: bool) -> list[str]:
        if is_contextual not in self._index_texts:
            sentences = self._require_chunk_contexts() if is_contextual else None
            self._index_texts[is_contextual] = build_index_texts(
                self.search_corpus, sentences
            )
        return self._index_texts[is_contextual]

    # 공통 BM25 값으로 색인을 만든다.
    # 예: bm25·hybrid 실행의 BM25 쪽 후보.
    def get_bm25(self, is_contextual: bool) -> Bm25Retriever:
        if is_contextual not in self._bm25_retrievers:
            bm25_settings = self.settings.common["retrieval"]["bm25"]
            self._bm25_retrievers[is_contextual] = Bm25Retriever(
                self.get_index_texts(is_contextual),
                k1=bm25_settings["k1"],
                b=bm25_settings["b"],
                epsilon=bm25_settings["epsilon"],
            )
        return self._bm25_retrievers[is_contextual]

    # 임베딩 모델을 불러와 조각 전체를 임베딩한 검색기를 돌려준다.
    # 예: dense·hybrid는 기성 모델, tuned_ 실행은 학습한 모델.
    def get_dense(
        self, embedding: EmbeddingVariant, is_contextual: bool
    ) -> DenseRetriever:
        key = (embedding, is_contextual)
        if key not in self._dense_retrievers:
            self._release_dense_retrievers()
            self._dense_retrievers[key] = self._build_dense(embedding, is_contextual)
        return self._dense_retrievers[key]

    # 올려 둔 임베딩 모델을 내린다. 임베딩 모델은 한 번에 하나만 GPU에 둔다.
    # 예: 8GB GPU에서 기성·학습 임베딩과 리랭커(각 2.4GB)를 한꺼번에 올리면 공유 메모리로 넘어가 멈춘 듯 느려진다.
    def _release_dense_retrievers(self) -> None:
        if not self._dense_retrievers:
            return
        self._dense_retrievers.clear()
        gc.collect()
        _empty_gpu_cache()

    # 공통 리랭커를 불러온다. 지시문은 공통 설정의 임베딩 지시문과 같다.
    # 예: dense_rerank·hybrid_rerank·tuned_hybrid_rerank.
    def get_reranker(self) -> Qwen3Reranker:
        if self._reranker is None:
            reranker_settings = self.settings.common["retrieval"]["reranker"]
            name_or_path, revision = self.model_sources["reranker"]
            self._reranker = Qwen3Reranker(
                name_or_path,
                instruction=self.settings.common["retrieval"]["dense"][
                    "query_instruction"
                ],
                revision=revision,
                settings={
                    "max_input_tokens": reranker_settings["max_input_tokens"],
                    "batch_size": reranker_settings["batch_size"],
                    "is_bfloat16": reranker_settings["compute_dtype"] == "bfloat16",
                },
            )
        return self._reranker

    # 임베딩 모델 하나로 DenseRetriever를 만든다. dtype·길이·배치는 공통 dense 값이다.
    # 예: get_dense가 처음 불릴 때.
    def _build_dense(
        self, embedding: EmbeddingVariant, is_contextual: bool
    ) -> DenseRetriever:
        dense_settings = self.settings.common["retrieval"]["dense"]
        name_or_path, revision = self.model_sources[embedding]
        if name_or_path is None:
            raise ValueError(
                f"{embedding} 임베딩 모델 위치가 없다(--tuned-model 등을 넘긴다)"
            )
        model = load_embedding_model(
            name_or_path,
            revision=revision,
            is_bfloat16=dense_settings["compute_dtype"] == "bfloat16",
            max_input_tokens=dense_settings["max_input_tokens"],
        )
        return DenseRetriever(
            model,
            self.get_index_texts(is_contextual),
            dense_settings["query_instruction"],
            batch_size=dense_settings["encode_batch_size"],
        )

    # 맥락 문장 표를 돌려준다. 없거나 빠진 조각이 있으면 멈춘다(섞인 색인으로 비교하지 않으려고).
    # 예: contextual 실행이 색인을 만들 때.
    def _require_chunk_contexts(self) -> dict[str, str]:
        if self.chunk_contexts is None:
            raise ValueError(
                "맥락 실행에는 --chunk-contexts(contextualize_chunks.py 결과)가 필요하다"
            )
        missing = [
            c
            for c in self.search_corpus.chunks
            if c.chunk_id not in self.chunk_contexts
        ]
        if missing:
            raise ValueError(
                f"맥락 문장이 없는 조각이 {len(missing)}개다. 맥락 만들기를 끝까지 돌린다"
            )
        return self.chunk_contexts


# 실행 설정대로 후보를 뽑고(필요하면 RRF·리랭킹) 최종 순위를 돌려준다. 후보 수는 공통값(20·20)이다.
# 예: evaluate_question이 문항마다 부르고 걸린 시간을 잰다.
def retrieve(
    run_spec: RunSpec, query: str, resources: SearchResources, *, min_reranker_score: float | None = None
) -> list[ScoredChunk]:
    retrieval_settings = resources.settings.common["retrieval"]
    depth = retrieval_settings["candidates_per_retriever"]
    rankings = []
    if run_spec.retrieve in (RetrieveMethod.BM25, RetrieveMethod.RRF):
        rankings.append(resources.get_bm25(run_spec.is_contextual).search(query, depth))
    if run_spec.retrieve in (RetrieveMethod.DENSE, RetrieveMethod.RRF):
        dense = resources.get_dense(run_spec.embedding, run_spec.is_contextual)
        rankings.append(dense.search(query, depth))
    candidates = rankings[0]
    if run_spec.retrieve == RetrieveMethod.RRF:
        fusion_k = retrieval_settings["fusion"]["k"]
        candidates = fuse_by_rrf(
            rankings, retrieval_settings["candidates_after_fusion"], fusion_k
        )
    if not run_spec.uses_reranker:
        return candidates
    index_texts = resources.get_index_texts(run_spec.is_contextual)
    reranked = resources.get_reranker().rerank(query, candidates, index_texts)
    ranking = fuse_with_first_stage(run_spec, reranked, candidates)
    if min_reranker_score is None:
        return ranking
    eligible = {chunk.index for chunk in reranked if chunk.score >= min_reranker_score}
    return [chunk for chunk in ranking if chunk.index in eligible]


# 리랭커 순위에 1단계(검색) 순위를 섞는다. 섞는 값이 없으면 리랭커 순위 그대로다.
# 예: 리랭커가 확신 없이 정답을 6위 밑으로 밀어도 1단계에서 높았으면 다시 올라오게 할 때.
def fuse_with_first_stage(
    run_spec: RunSpec, reranked: list[ScoredChunk], candidates: list[ScoredChunk]
) -> list[ScoredChunk]:
    if run_spec.first_stage_fusion is None:
        return reranked
    fusion_k, first_stage_weight = run_spec.first_stage_fusion
    return fuse_by_rrf(
        [reranked, candidates], len(candidates), fusion_k, [1.0, first_stage_weight]
    )


# 문항 하나를 검색하고 서비스 규칙으로 입력에 넣은 뒤 결과 한 줄을 만든다. 지연은 검색만 잰다.
# 예: 공통 계획의 '질문 인코딩·검색·결합·리랭킹 포함, 입력 조립 제외'.
def evaluate_question(
    run_spec: RunSpec,
    target: EvaluationTarget,
    resources: SearchResources,
    packer: ServicePacker,
) -> dict:
    started_at = time.perf_counter()
    ranking = retrieve(run_spec, target.question.question, resources)
    retrieval_ms = (time.perf_counter() - started_at) * 1000
    final_top_k = resources.settings.common["retrieval"]["final_top_k"]
    top_chunks = [
        resources.search_corpus.chunks[s.index] for s in ranking[:final_top_k]
    ]
    packed_input = packer.pack(target.persona, target.question.question, top_chunks)
    return build_result_row(
        run_spec, target, ranking, packed_input, retrieval_ms, resources
    )


# 문항별 결과 한 줄을 만든다. packed 칸은 판정기가 그대로 읽는 실제 모델 입력 근거다.
# 예: <out-dir>/<실행>/<dev|holdout>.jsonl 한 줄.
def build_result_row(
    run_spec: RunSpec,
    target: EvaluationTarget,
    ranking: list[ScoredChunk],
    packed_input: PackedInput,
    retrieval_ms: float,
    resources: SearchResources,
) -> dict:
    question = target.question
    search_corpus = resources.search_corpus
    ranked_chunks = [search_corpus.chunks[scored.index] for scored in ranking]
    ranked_context_ids = [chunk.context_id for chunk in ranked_chunks]
    answer_chunk = find_answer_chunk(question, search_corpus)
    answer_chunk_id = answer_chunk.chunk_id if answer_chunk else None
    return {
        "id": question.question_id,
        "set": target.set_name,
        "run": run_spec.name,
        "question": question.question,
        "reference": question.answer_text,
        "persona": target.persona,
        "context_id": question.context_id,
        "context_rank": _find_rank(ranked_context_ids, question.context_id),
        "answer_chunk_rank": _find_rank(
            [c.chunk_id for c in ranked_chunks], answer_chunk_id
        ),
        "hit_at_5": question.context_id in ranked_context_ids[:5],
        "packed_context_id_hit": is_context_packed(question, packed_input),
        "answer_packed": is_answer_packed(question, packed_input, search_corpus),
        "answer_text_anywhere": is_answer_text_anywhere(question, packed_input),
        "input_tokens": packed_input.input_tokens,
        "retrieval_ms": round(retrieval_ms, 2),
        "ranked": _to_ranked_rows(ranking, ranked_chunks),
        "packed": _to_packed_rows(packed_input),
        "error": None,
    }


# 실행 하나를 문항 목록 전체에 돌린다. 먼저 몇 문항으로 데워 두고, 실패는 줄로 남긴다.
# 예: run_all이 실행·문항 묶음마다 부른다.
def evaluate_run(
    run_spec: RunSpec,
    targets: list[EvaluationTarget],
    resources: SearchResources,
    packer: ServicePacker,
) -> list[dict]:
    for target in targets[:WARMUP_QUERY_COUNT]:
        retrieve(run_spec, target.question.question, resources)
    result_rows = []
    for target in targets:
        result_rows.append(
            _evaluate_or_record_error(run_spec, target, resources, packer)
        )
        _check_error_limit(run_spec, result_rows)
    return result_rows


# 문항별 결과로 요약 수치를 만든다. 분모는 전체 문항 수이고 오류 문항은 지표에서 실패로 센다.
# 예: summary.json·summary.md의 한 칸.
def summarize_rows(result_rows: list[dict]) -> dict:
    ok_rows = [row for row in result_rows if row["error"] is None]
    latencies_ms = [row["retrieval_ms"] for row in ok_rows] or [0.0]
    input_tokens = [row["input_tokens"] for row in ok_rows] or [0]
    return {
        "questions": len(result_rows),
        "errors": len(result_rows) - len(ok_rows),
        "answer_packed": _count_true(ok_rows, "answer_packed"),
        "answer_text_anywhere": _count_true(ok_rows, "answer_text_anywhere"),
        "hit_at_5": _count_true(ok_rows, "hit_at_5"),
        "packed_context_id_hit": _count_true(ok_rows, "packed_context_id_hit"),
        "hit_at_1": sum(row["context_rank"] == 1 for row in ok_rows),
        "candidate_hit": sum(row["context_rank"] is not None for row in ok_rows),
        "truncated_questions": sum(_has_truncated_chunk(row) for row in ok_rows),
        "mean_input_tokens": round(float(np.mean(input_tokens)), 1),
        "max_input_tokens": int(max(input_tokens)),
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 1),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 1),
    }


# 같은 문항에서 비교 실행 대비 대리 지표가 X→O, O→X로 바뀐 수를 센다.
# 예: 공통 계획의 'BM25와 비교해 같은 문항의 O→X, X→O'.
def compare_with_baseline(result_rows: list[dict], baseline_rows: list[dict]) -> dict:
    baseline_by_id = {row["id"]: row for row in baseline_rows}
    changes = {"x_to_o": 0, "o_to_x": 0, "same": 0}
    for row in result_rows:
        before = bool(baseline_by_id[row["id"]].get("answer_packed"))
        after = bool(row.get("answer_packed"))
        changes[_to_change_name(before, after)] += 1
    return changes


# 실행 목록 × 문항 묶음을 모두 돌려 문항별 파일·요약을 쓴다. 끝난 파일은 다시 계산하지 않는다.
# 예: main이 부른다.
def run_all(
    run_specs: list[RunSpec],
    targets_by_set: dict[str, list[EvaluationTarget]],
    resources: SearchResources,
    packer: ServicePacker,
    out_dir: Path,
    is_forced: bool,
) -> dict:
    rows_by_run = {}
    for run_spec in run_specs:
        for set_name, targets in targets_by_set.items():
            result_path = out_dir / run_spec.name / f"{set_name}.jsonl"
            rows = _load_finished_rows(result_path, targets, is_forced)
            if rows is None:
                rows = evaluate_run(run_spec, targets, resources, packer)
                _write_jsonl(result_path, rows)
            rows_by_run[(run_spec.name, set_name)] = rows
            print(
                run_spec.name,
                set_name,
                json.dumps(summarize_rows(rows), ensure_ascii=False),
            )
    return rows_by_run


# 문항 묶음(dev, holdout)을 만든다. dev는 팀 배정표, 홀드아웃은 팀과 같은 assign()으로 페르소나를 정한다.
# 예: load_targets(settings, prompt, ["dev"], limit=None)
def load_targets(
    settings: ExperimentSettings, prompt: dict, set_names: list[str], limit: int | None
) -> dict[str, list[EvaluationTarget]]:
    targets_by_set = {}
    for set_name in set_names:
        questions, personas = _load_questions_and_personas(settings, prompt, set_name)
        targets = [
            EvaluationTarget(set_name, q, personas[q.question_id]) for q in questions
        ]
        targets_by_set[set_name] = targets[:limit] if limit else targets
    return targets_by_set


# 요약표를 마크다운으로 만든다. 대리 지표 다음에 Hit@5와 지연을 둔다(공통 계획의 비교 순서).
# 예: summary.md
def to_summary_markdown(summary: dict, set_names: list[str]) -> str:
    lines = []
    for set_name in set_names:
        lines.extend(_to_set_table_lines(summary, set_name))
    return "\n".join(lines) + "\n"


# 실행·문항 묶음을 고르고 전부 돌려 결과 폴더를 채운다.
# 예: python -m research.experiments.jeongro.261208-learned-rag.run_rag --runs bm25 hybrid_rerank
def main() -> None:
    arguments = _parse_arguments()
    if "final" in arguments.sets:
        if not arguments.i_confirm_frozen:
            raise ValueError("final은 설정 동결 뒤 --i-confirm-frozen으로만 연다")
        rag_data_module.unseal_final()
    settings = load_settings()
    _check_common_inputs(settings)
    if arguments.candidates:  # 후보 수 비교 실험: 공통값(20) 대신 쓴다
        retrieval_settings = settings.common["retrieval"]
        retrieval_settings["candidates_per_retriever"] = arguments.candidates
        retrieval_settings["candidates_after_fusion"] = arguments.candidates
        print(f"후보 {arguments.candidates}개(공통값 20 대신)", flush=True)
    search_corpus = build_search_corpus(
        load_corpus(), Inputs().tokenizer, arguments.overlap_tokens
    )
    if arguments.overlap_tokens:  # 겹침 비교 실험: 조각 수가 공통값과 다르다
        print(
            f"overlap {arguments.overlap_tokens}: 조각 {len(search_corpus.chunks)}개",
            flush=True,
        )
    else:
        _check_chunk_count(settings, search_corpus)
    run_specs = _choose_run_specs(settings, arguments.runs)
    resources = SearchResources(
        settings,
        search_corpus,
        _to_model_sources(settings, arguments),
        _load_contexts(arguments),
    )
    prompt = community_inputs.load_prompt(arguments.prompt)  # v5 sha256을 확인한다
    packer = ServicePacker(prompt, settings.common["packing"]["max_input_tokens"])
    targets_by_set = load_targets(settings, prompt, arguments.sets, arguments.limit)
    out_dir = arguments.out_dir or _choose_default_out_dir(settings, arguments)
    rows_by_run = run_all(
        run_specs, targets_by_set, resources, packer, out_dir, arguments.force
    )
    summary = _build_summary(rows_by_run, run_specs, arguments.sets)
    _write_summary_files(out_dir, summary, arguments, settings)
    print(to_summary_markdown(summary, arguments.sets))


# 명령줄 인자를 읽는다.
# 예: main이 처음에 부른다.
def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runs", nargs="*", default=None, help="기본: 공통 5개 + config.yaml runs"
    )
    parser.add_argument(
        "--sets", nargs="+", default=["dev"], choices=["dev", "holdout", "final"]
    )
    parser.add_argument(
        "--tuned-model", default=None, help="train_embedding.py 결과 폴더"
    )
    parser.add_argument(
        "--tuned-contextual-model", default=None, help="맥락 글로 학습한 폴더"
    )
    parser.add_argument("--chunk-contexts", type=Path, default=None)
    parser.add_argument(
        "--prompt",
        default=community_inputs.PROMPT,
        help="Windows: git show로 뽑은 LF 사본",
    )
    parser.add_argument(
        "--base-embedding-model", default=None, help="점검용: 공통 모델 대신"
    )
    parser.add_argument("--reranker-model", default=None, help="점검용: 공통 모델 대신")
    parser.add_argument("--limit", type=int, default=None, help="점검용: 앞 N문항만")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--i-confirm-frozen",
        action="store_true",
        help="설정 동결(test100-freeze.md) 뒤 final을 열 때만 준다",
    )
    parser.add_argument(
        "--candidates",
        type=int,
        default=None,
        help="검색기마다·섞은 뒤 후보 수. 비우면 공통값(20)",
    )
    parser.add_argument(
        "--overlap-tokens",
        type=int,
        default=0,
        help="0이면 공통 설정(겹침 없음). 겹침 비교 실험용",
    )
    parser.add_argument(
        "--force", action="store_true", help="끝난 결과 파일도 다시 계산"
    )
    return parser.parse_args()


# 공통 입력 파일(말뭉치·dev·배정표)의 sha256이 공통 설정과 같은지 본다. 다르면 멈춘다.
# 예: main이 검색 전에 부른다. 지시문·토크나이저는 load_prompt·Inputs가 따로 확인한다.
def _check_common_inputs(settings: ExperimentSettings) -> None:
    data_settings = settings.common["data"]
    for path_key, sha256_key in (
        ("corpus", "corpus_sha256"),
        ("dev", "dev_sha256"),
        ("dev_personas", "dev_personas_sha256"),
    ):
        actual_sha256 = hashlib.sha256(
            Path(data_settings[path_key]).read_bytes()
        ).hexdigest()
        if actual_sha256 != data_settings[sha256_key]:
            raise ValueError(f"{data_settings[path_key]} sha256이 공통 설정과 다르다")


# 조각 수가 공통 설정(6,204)과 같은지 본다.
# 예: 토크나이저나 자르는 코드가 바뀌었는지 잡을 때.
def _check_chunk_count(
    settings: ExperimentSettings, search_corpus: SearchCorpus
) -> None:
    expected_count = settings.common["chunking"]["expected_chunk_count"]
    if len(search_corpus.chunks) != expected_count:
        raise ValueError(
            f"조각 수 {len(search_corpus.chunks)} ≠ 공통값 {expected_count}"
        )


# 이름으로 실행을 고른다. 이름이 없으면 전부다.
# 예: --runs bm25 tuned_hybrid_rerank
def _choose_run_specs(
    settings: ExperimentSettings, run_names: list[str] | None
) -> list[RunSpec]:
    run_specs = list_run_specs(settings)
    if not run_names:
        return run_specs
    known_names = {run_spec.name for run_spec in run_specs}
    unknown_names = [name for name in run_names if name not in known_names]
    if unknown_names:
        raise ValueError(
            f"모르는 실행: {unknown_names}. 있는 실행: {sorted(known_names)}"
        )
    return [run_spec for run_spec in run_specs if run_spec.name in run_names]


# 모델 위치(이름 또는 폴더, 리비전) 표를 만든다. 점검용 덮어쓰기가 있으면 리비전은 비운다.
# 예: SearchResources가 모델을 불러올 때 쓴다.
def _to_model_sources(
    settings: ExperimentSettings, arguments: argparse.Namespace
) -> dict:
    dense_settings = settings.common["retrieval"]["dense"]
    reranker_settings = settings.common["retrieval"]["reranker"]
    return {
        EmbeddingVariant.BASE: _choose_source(
            arguments.base_embedding_model,
            dense_settings["model"],
            dense_settings["revision"],
        ),
        EmbeddingVariant.TUNED: (arguments.tuned_model, None),
        EmbeddingVariant.TUNED_CONTEXTUAL: (arguments.tuned_contextual_model, None),
        "reranker": _choose_source(
            arguments.reranker_model,
            reranker_settings["model"],
            reranker_settings["revision"],
        ),
    }


# 덮어쓸 모델이 있으면 그것을(리비전 없이), 없으면 공통 모델과 리비전을 돌려준다.
# 예: _to_model_sources가 부른다.
def _choose_source(override: str | None, model_name: str, revision: str) -> tuple:
    if override:
        return override, None
    return model_name, revision


# 맥락 문장 파일(조각 ID → 문장)을 읽는다. 없으면 None.
# 예: contextual 실행이 있을 때만 쓴다.
def _load_contexts(arguments: argparse.Namespace) -> dict[str, str] | None:
    if arguments.chunk_contexts is None:
        return None
    rows = read_rows(arguments.chunk_contexts)
    return {row["chunk_id"]: row["context_sentence"] for row in rows}


# 결과 폴더 기본값. 점검(일부 문항·모델 덮어쓰기)은 본 결과와 섞이지 않게 check/에 쓴다.
# 예: --out-dir를 안 줬을 때.
def _choose_default_out_dir(
    settings: ExperimentSettings, arguments: argparse.Namespace
) -> Path:
    is_check = bool(
        arguments.limit or arguments.base_embedding_model or arguments.reranker_model
    )
    return settings.output_dir / ("check" if is_check else "runs")


# 문항과 페르소나 표를 불러온다. final은 이 함수로 열 수 없다.
# 예: load_targets가 문항 묶음마다 부른다.
def _load_questions_and_personas(
    settings: ExperimentSettings, prompt: dict, set_name: str
) -> tuple[list[Question], dict[str, str]]:
    if set_name == "final":  # 팀 배정표 그대로(설정 동결 뒤에만 열린다)
        rows = read_rows(rag_data_module.FINAL_PERSONAS_PATH)
        return load_questions("final"), {
            row["question_id"]: row["persona"] for row in rows
        }
    if set_name == "dev":
        rows = read_rows(Path(settings.common["data"]["dev_personas"]))
        return load_questions("dev"), {
            row["question_id"]: row["persona"] for row in rows
        }
    holdout_ratio = settings.experiment["embedding_training"]["holdout_ratio"]
    _, holdout_questions = split_train_documents(load_questions("train"), holdout_ratio)
    roles = list(prompt["personas"])
    assignments = community_inputs.assign(
        [q.question_id for q in holdout_questions], roles
    )
    return holdout_questions, {
        row["question_id"]: row["persona"] for row in assignments
    }


# 실패한 문항도 결과 줄로 남긴다. 지표에서는 실패로 센다(공통 계획의 '기술 오류').
# 예: evaluate_run이 문항마다 부른다.
def _evaluate_or_record_error(
    run_spec: RunSpec,
    target: EvaluationTarget,
    resources: SearchResources,
    packer: ServicePacker,
) -> dict:
    try:
        return evaluate_question(run_spec, target, resources, packer)
    except Exception as error:  # 문항 하나의 실패로 실행 전체를 버리지 않는다
        return {
            "id": target.question.question_id,
            "set": target.set_name,
            "run": run_spec.name,
            "error": f"{type(error).__name__}: {error}",
        }


# 실패가 너무 많으면 멈춘다.
# 예: 모델 경로가 틀려 모든 문항이 실패하는 경우.
def _check_error_limit(run_spec: RunSpec, result_rows: list[dict]) -> None:
    error_rows = [row for row in result_rows if row["error"] is not None]
    if len(error_rows) >= TECHNICAL_ERROR_LIMIT:
        raise RuntimeError(
            f"{run_spec.name}: 오류 {len(error_rows)}건. 첫 오류: {error_rows[0]['error']}"
        )


# 이미 끝난 결과 파일이 같은 문항 목록이면 그대로 쓴다. 아니면 None.
# 예: Colab이 끊겨 다시 돌릴 때 끝난 실행을 건너뛴다.
def _load_finished_rows(
    result_path: Path, targets: list[EvaluationTarget], is_forced: bool
) -> list[dict] | None:
    if is_forced or not result_path.is_file():
        return None
    rows = read_rows(result_path)
    expected_ids = [target.question.question_id for target in targets]
    if [row["id"] for row in rows] != expected_ids:
        return None
    return rows


# 순위 목록에서 값이 처음 나오는 등수(1부터)를 돌려준다. 없으면 None.
# 예: 정답 지문이 몇 위로 떴는지.
def _find_rank(values: list, wanted) -> int | None:
    if wanted is None or wanted not in values:
        return None
    return values.index(wanted) + 1


# 순위를 결과 파일용 줄로 바꾼다.
# 예: build_result_row의 ranked 칸.
def _to_ranked_rows(ranking: list[ScoredChunk], ranked_chunks: list) -> list[dict]:
    return [
        {
            "rank": rank,
            "chunk_id": chunk.chunk_id,
            "context_id": chunk.context_id,
            "score": round(scored.score, 6),
        }
        for rank, (scored, chunk) in enumerate(zip(ranking, ranked_chunks), start=1)
    ]


# 실제 입력에 들어간 근거를 판정기가 읽을 모양으로 바꾼다. text는 잘린 경우 잘린 그대로다.
# 예: build_result_row의 packed 칸.
def _to_packed_rows(packed_input: PackedInput) -> list[dict]:
    return [
        {
            "evidence_id": packed.evidence_id,
            "chunk_id": packed.chunk.chunk_id,
            "context_id": packed.chunk.context_id,
            "title": packed.chunk.title,
            "text": packed.chunk.text[: packed.kept_characters],
            "is_truncated": packed.is_truncated,
        }
        for packed in packed_input.packed_chunks
    ]


# 참인 줄 수를 센다.
# 예: summarize_rows의 각 지표.
def _count_true(rows: list[dict], key: str) -> int:
    return sum(bool(row[key]) for row in rows)


# 문항 입력에 잘린 조각이 있는지 본다.
# 예: 요약의 '잘림' 칸.
def _has_truncated_chunk(row: dict) -> bool:
    return any(packed["is_truncated"] for packed in row["packed"])


# 전후 참·거짓을 바뀐 방향 이름으로 바꾼다.
# 예: compare_with_baseline이 문항마다 부른다.
def _to_change_name(before: bool, after: bool) -> str:
    if before == after:
        return "same"
    return "x_to_o" if after else "o_to_x"


# 실행·문항 묶음별 요약과 BM25 대비 변화를 모은다.
# 예: main이 결과 파일을 쓰기 전에 부른다.
def _build_summary(
    rows_by_run: dict, run_specs: list[RunSpec], set_names: list[str]
) -> dict:
    summary = {}
    for run_spec in run_specs:
        summary[run_spec.name] = {}
        for set_name in set_names:
            rows = rows_by_run[(run_spec.name, set_name)]
            set_summary = summarize_rows(rows)
            baseline_rows = rows_by_run.get(("bm25", set_name))
            if baseline_rows and run_spec.name != "bm25":
                set_summary["vs_bm25"] = compare_with_baseline(rows, baseline_rows)
            summary[run_spec.name][set_name] = set_summary
    return summary


# 문항 묶음 하나의 요약표 줄을 만든다.
# 예: to_summary_markdown이 묶음마다 부른다.
def _to_set_table_lines(summary: dict, set_name: str) -> list[str]:
    lines = [
        f"### {set_name}",
        "",
        "| 실행 | 정답 구절 입력(대리) | Hit@5 | 입력 ID Hit | Hit@1 | 후보 Hit@20 | p50/p95 ms "
        "| 잘림 | 오류 | BM25 대비 X→O / O→X |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run_name, set_summaries in summary.items():
        lines.append(_to_table_row(run_name, set_summaries[set_name]))
    lines.append("")
    return lines


# 요약 한 칸을 표의 한 줄로 바꾼다.
# 예: _to_set_table_lines가 실행마다 부른다.
def _to_table_row(run_name: str, set_summary: dict) -> str:
    total = set_summary["questions"]
    changes = set_summary.get("vs_bm25")
    change_text = f"{changes['x_to_o']} / {changes['o_to_x']}" if changes else "—"
    return (
        f"| {run_name} | {set_summary['answer_packed']}/{total} | {set_summary['hit_at_5']}/{total} "
        f"| {set_summary['packed_context_id_hit']}/{total} | {set_summary['hit_at_1']}/{total} "
        f"| {set_summary['candidate_hit']}/{total} "
        f"| {set_summary['p50_ms']} / {set_summary['p95_ms']} "
        f"| {set_summary['truncated_questions']} | {set_summary['errors']} | {change_text} |"
    )


# summary.json·summary.md·environment.json을 쓴다.
# 예: main의 마지막 단계.
def _write_summary_files(
    out_dir: Path,
    summary: dict,
    arguments: argparse.Namespace,
    settings: ExperimentSettings,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(
        to_summary_markdown(summary, arguments.sets), encoding="utf-8"
    )
    environment = _describe_environment(arguments, settings)
    (out_dir / "environment.json").write_text(
        json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# 실행 환경(패키지·GPU·코드 커밋·설정 sha256·모델 위치)을 기록한다.
# 예: 공통 계획의 '장비와 라이브러리 버전을 저장한다'.
def _describe_environment(
    arguments: argparse.Namespace, settings: ExperimentSettings
) -> dict:
    return {
        "python": platform.python_version(),
        "packages": {name: _find_version(name) for name in PACKAGE_NAMES},
        "device": _find_device_name(),
        "git_head": _find_git_head(),
        "common_config_sha256": settings.experiment["common_config_sha256"],
        "arguments": {key: str(value) for key, value in vars(arguments).items()},
        "corpus_path": str(DATA / "corpus.jsonl"),
    }


# 설치된 패키지 버전을 돌려준다. 없으면 '설치 안 됨'.
# 예: environment.json의 packages.
def _find_version(package_name: str) -> str:
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return "설치 안 됨"


# GPU 캐시를 비운다. torch가 없거나 GPU가 없으면 아무것도 안 한다.
# 예: 임베딩 모델을 내린 뒤 메모리를 돌려줄 때.
def _empty_gpu_cache() -> None:
    try:
        import torch  # 무거운 패키지라 Colab·점검 환경에서만 설치한다
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# GPU 이름을 돌려준다. torch가 없거나 GPU가 없으면 cpu.
# 예: environment.json의 device.
def _find_device_name() -> str:
    try:
        import torch  # 무거운 패키지라 Colab·점검 환경에서만 설치한다
    except ImportError:
        return "cpu"
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


# 지금 코드의 git 커밋을 돌려준다. 저장소가 아니면 '확인 불가'.
# 예: environment.json의 git_head.
def _find_git_head() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        )
    except OSError:  # git이 설치되지 않은 컴퓨터
        return "확인 불가"
    return result.stdout.strip() if result.returncode == 0 else "확인 불가"


# 줄마다 JSON 하나를 LF·UTF-8로 쓴다.
# 예: 문항별 결과 파일.
def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


if __name__ == "__main__":
    main()
