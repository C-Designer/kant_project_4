"""리랭커 실행과 그 1단계 실행의 결과 파일로, 두 순위를 섞은 실행 결과를 모델 없이 다시 만든다.
온라인 실행(run_rag의 first_stage_fusion)과 같은 함수로 섞고 같은 규칙으로 입력을 넣는다. 지연은 리랭커 실행 값을 쓴다."""

import argparse
import json
from pathlib import Path

from research.evaluation import community_inputs
from research.evaluation.run_dev import Inputs
from scripts.freeze_splits import read_rows

from .rag_data import build_search_corpus, load_corpus, unseal_final
from .retrievers import ScoredChunk
from .run_rag import (
    EvaluationTarget,
    SearchResources,
    build_result_row,
    compare_with_baseline,
    fuse_with_first_stage,
    load_targets,
    summarize_rows,
)
from .service_packing import ServicePacker
from .settings import RunSpec, list_run_specs, load_settings


# 결과 파일의 순위 칸(ranked)을 조각 번호 순위로 되돌린다.
# 예: 1단계·리랭커 결과를 fuse_with_first_stage에 넘길 때.
def to_scored_chunks(
    ranked_rows: list[dict], chunk_index_by_id: dict[str, int]
) -> list[ScoredChunk]:
    return [
        ScoredChunk(chunk_index_by_id[row["chunk_id"]], row["score"])
        for row in ranked_rows
    ]


# 문항 하나의 섞은 순위를 만든다. 두 실행의 후보 조각이 다르면 멈춘다(같은 1단계 검색이어야 한다).
# 예: tuned_hybrid와 tuned_hybrid_rerank의 같은 문항 결과.
def fuse_question(
    run_spec: RunSpec,
    first_stage_row: dict,
    reranked_row: dict,
    chunk_index_by_id: dict[str, int],
) -> list[ScoredChunk]:
    candidates = to_scored_chunks(first_stage_row["ranked"], chunk_index_by_id)
    reranked = to_scored_chunks(reranked_row["ranked"], chunk_index_by_id)
    if {c.index for c in candidates} != {c.index for c in reranked}:
        raise ValueError(f"{first_stage_row['id']}: 두 실행의 후보 조각이 다르다")
    return fuse_with_first_stage(run_spec, reranked, candidates)


# 섞은 순위로 입력을 다시 넣고 결과 한 줄을 만든다. 둘 중 하나가 실패한 문항은 실패로 남긴다.
# 예: build_fused_rows가 문항마다 부른다.
def build_fused_row(
    run_spec: RunSpec,
    target: EvaluationTarget,
    source_rows: tuple[dict, dict],
    packer: ServicePacker,
    resources: SearchResources,
) -> dict:
    first_stage_row, reranked_row = source_rows
    if first_stage_row["error"] or reranked_row["error"]:
        error = first_stage_row["error"] or reranked_row["error"]
        return {
            "id": target.question.question_id,
            "set": target.set_name,
            "run": run_spec.name,
            "error": error,
        }
    chunks = resources.search_corpus.chunks
    chunk_index_by_id = resources.get_chunk_index_by_id()
    ranking = fuse_question(run_spec, first_stage_row, reranked_row, chunk_index_by_id)
    final_top_k = resources.settings.common["retrieval"]["final_top_k"]
    top_chunks = [chunks[scored.index] for scored in ranking[:final_top_k]]
    packed_input = packer.pack(target.persona, target.question.question, top_chunks)
    retrieval_ms = reranked_row[
        "retrieval_ms"
    ]  # 섞는 계산은 마이크로초 단위라 리랭커 실행 지연을 쓴다
    return build_result_row(
        run_spec, target, ranking, packed_input, retrieval_ms, resources
    )


# 문항 묶음 하나의 섞은 결과를 모두 만든다.
# 예: main이 dev·홀드아웃마다 부른다.
def build_fused_rows(
    run_spec: RunSpec,
    targets: list[EvaluationTarget],
    source_rows_by_id: dict[str, tuple[dict, dict]],
    packer: ServicePacker,
    resources: SearchResources,
) -> list[dict]:
    return [
        build_fused_row(
            run_spec,
            target,
            source_rows_by_id[target.question.question_id],
            packer,
            resources,
        )
        for target in targets
    ]


# 섞은 실행 결과 파일과 요약을 쓴다.
# 예: python -m research.experiments.jeongro.261208-learned-rag.fuse_runs --run tuned_hybrid_rerank_rrf
#     --first-stage tuned_hybrid --reranked tuned_hybrid_rerank --runs-dir <runs 폴더>
def main() -> None:
    arguments = _parse_arguments()
    if "final" in arguments.sets:
        if not arguments.i_confirm_frozen:
            raise ValueError("final은 설정 동결 뒤 --i-confirm-frozen으로만 연다")
        unseal_final()
    settings = load_settings()
    run_spec = _find_run_spec(settings, arguments.run)
    search_corpus = build_search_corpus(
        load_corpus(), Inputs().tokenizer, arguments.overlap_tokens
    )
    resources = SearchResources(settings, search_corpus, {}, None)  # 모델은 쓰지 않는다
    prompt = community_inputs.load_prompt(arguments.prompt)
    packer = ServicePacker(prompt, settings.common["packing"]["max_input_tokens"])
    targets_by_set = load_targets(settings, prompt, arguments.sets, None)
    for set_name, targets in targets_by_set.items():
        source_rows_by_id = _load_source_rows(arguments, set_name)
        rows = build_fused_rows(run_spec, targets, source_rows_by_id, packer, resources)
        _write_jsonl(arguments.runs_dir / run_spec.name / f"{set_name}.jsonl", rows)
        _print_summary(run_spec, set_name, rows, arguments.runs_dir)


# 명령줄 인자를 읽는다.
# 예: main이 처음에 부른다.
def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run", required=True, help="config.yaml에 first_stage_fusion이 있는 실행 이름"
    )
    parser.add_argument(
        "--first-stage", required=True, help="리랭커 전 실행 이름(예: tuned_hybrid)"
    )
    parser.add_argument(
        "--reranked", required=True, help="리랭커 실행 이름(예: tuned_hybrid_rerank)"
    )
    parser.add_argument(
        "--sets", nargs="+", default=["dev"], choices=["dev", "holdout", "final"]
    )
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--prompt", default=community_inputs.PROMPT)
    parser.add_argument(
        "--overlap-tokens", type=int, default=0, help="run_rag와 같은 값을 준다"
    )
    parser.add_argument(
        "--i-confirm-frozen", action="store_true", help="설정 동결 뒤 final을 열 때만"
    )
    return parser.parse_args()


# 설정에서 섞는 실행을 찾는다. 섞는 값이 없으면 멈춘다.
# 예: --run tuned_hybrid_rerank_rrf
def _find_run_spec(settings, run_name: str) -> RunSpec:
    run_specs = {run_spec.name: run_spec for run_spec in list_run_specs(settings)}
    run_spec = run_specs.get(run_name)
    if run_spec is None or run_spec.first_stage_fusion is None:
        raise ValueError(
            f"{run_name}: config.yaml에 first_stage_fusion이 있는 실행이 아니다"
        )
    return run_spec


# 두 실행의 결과 파일을 문항 ID로 짝지어 읽는다.
# 예: build_fused_rows의 입력.
def _load_source_rows(
    arguments: argparse.Namespace, set_name: str
) -> dict[str, tuple[dict, dict]]:
    first_stage_rows = read_rows(
        arguments.runs_dir / arguments.first_stage / f"{set_name}.jsonl"
    )
    reranked_rows = {
        r["id"]: r
        for r in read_rows(
            arguments.runs_dir / arguments.reranked / f"{set_name}.jsonl"
        )
    }
    return {
        row["id"]: (_with_error_key(row), _with_error_key(reranked_rows[row["id"]]))
        for row in first_stage_rows
    }


# 결과 줄에 error 칸이 없으면 None으로 채운다.
# 예: _load_source_rows가 부른다.
def _with_error_key(row: dict) -> dict:
    return {"error": None, **row}


# 요약을 찍는다. 같은 폴더에 bm25 결과가 있으면 대리 지표 변화도 찍는다.
# 예: main이 문항 묶음마다 부른다.
def _print_summary(
    run_spec: RunSpec, set_name: str, rows: list[dict], runs_dir: Path
) -> None:
    summary = summarize_rows(rows)
    baseline_path = runs_dir / "bm25" / f"{set_name}.jsonl"
    if baseline_path.is_file():
        summary["vs_bm25"] = compare_with_baseline(rows, read_rows(baseline_path))
    print(run_spec.name, set_name, json.dumps(summary, ensure_ascii=False))


# 줄마다 JSON 하나를 LF·UTF-8로 쓴다.
# 예: 섞은 실행의 문항별 결과 파일.
def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


if __name__ == "__main__":
    main()
