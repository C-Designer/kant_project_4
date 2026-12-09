"""test100 제출용 모델 입력(Base/SFT 공통 검색 입력)을 내보낸다. 결과 파일의 순위로 서비스 입력을 다시 조립해
문항마다 messages를 쓰고, 결과 파일에 남은 입력 조각과 같은지 확인한다. 문항·배정표·입력·결과 파일 sha256을 기록한다."""

import argparse
import hashlib
import json
from pathlib import Path

from research.evaluation import community_inputs
from research.evaluation.run_dev import Inputs

from .luna_fallback import NEIGHBOR_WIDTH, to_neighbor_chunks
from .rag_data import (
    CANDIDATE_FILES,
    FINAL_PERSONAS_PATH,
    SPLIT_DIR,
    build_search_corpus,
    load_corpus,
    unseal_final,
)
from .run_rag import SearchResources, load_targets
from .service_packing import ServicePacker
from .settings import load_settings


# 파일 sha256. 줄끝을 LF로 맞춘 값(팀원 기록과 같은 기준)과 원본 값을 함께 준다.
# 예: final.jsonl이 Windows 작업 트리에서 CRLF여도 팀 기록 sha와 비교할 수 있게.
def file_sha256(path: Path) -> dict:
    raw = path.read_bytes()
    return {
        "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "sha256_lf": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
    }


# 실행 하나의 모델 입력을 문항마다 다시 조립해 쓴다. 결과 파일의 입력 조각과 다르면 멈춘다.
# 예: bm25(조각 5개 그대로)와 채택 설정(앞뒤 붙이기)을 같은 함수로 내보낸다.
def export_run(
    run_name, set_name, is_neighbor_input, targets, resources, packer, runs_dir
) -> Path:
    rows = {
        json.loads(line)["id"]: json.loads(line)
        for line in (runs_dir / run_name / f"{set_name}.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    }
    chunk_index_by_id = resources.get_chunk_index_by_id()
    chunks = resources.search_corpus.chunks
    top_k = resources.settings.common["retrieval"]["final_top_k"]
    out_path = runs_dir / run_name / f"{set_name}.inputs.jsonl"
    with open(out_path, "w", encoding="utf-8", newline="\n") as stream:
        for target in targets:
            row = rows[target.question.question_id]
            if row.get("error"):
                raise ValueError(
                    f"{row['id']}: 실패한 문항이 있어 입력을 내보내지 않는다"
                )
            top_chunks = [
                chunks[chunk_index_by_id[r["chunk_id"]]] for r in row["ranked"][:top_k]
            ]
            if is_neighbor_input:
                top_chunks = to_neighbor_chunks(
                    top_chunks, resources.search_corpus, NEIGHBOR_WIDTH
                )
            packed = packer.pack(target.persona, target.question.question, top_chunks)
            packed_ids = [p.chunk.chunk_id for p in packed.packed_chunks]
            if packed_ids != [p["chunk_id"] for p in row["packed"]]:
                raise ValueError(
                    f"{row['id']}: 결과 파일의 입력 조각과 다시 조립한 조각이 다르다"
                )
            stream.write(
                json.dumps(
                    {
                        "id": target.question.question_id,
                        "persona": target.persona,
                        "messages": packed.messages,
                        "evidence_chunk_ids": packed_ids,
                        "input_tokens": packed.input_tokens,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return out_path


# 내보내고 sha256 기록(<runs-dir>/<set>-manifest.json)을 쓴다.
# 예: python -m research.experiments.jeongro.261208-learned-rag.export_inputs --runs-dir <폴더> --sets final
#     --plain-runs bm25 --neighbor-runs tuned_hybrid_rerank_rrf_k10_w2-w1 --i-confirm-frozen
def main() -> None:
    arguments = _parse_arguments()
    if arguments.set == "final":
        if not arguments.i_confirm_frozen:
            raise ValueError("final은 설정 동결 뒤 --i-confirm-frozen으로만 연다")
        unseal_final()
    settings = load_settings()
    search_corpus = build_search_corpus(load_corpus(), Inputs().tokenizer)
    resources = SearchResources(settings, search_corpus, {}, None)
    prompt = community_inputs.load_prompt(arguments.prompt)
    packer = ServicePacker(prompt, settings.common["packing"]["max_input_tokens"])
    targets = load_targets(settings, prompt, [arguments.set], None)[arguments.set]
    manifest = {"set": arguments.set, "questions": len(targets), "files": {}}
    if arguments.set == "final":
        manifest["files"]["questions"] = file_sha256(SPLIT_DIR / "final.jsonl")
        manifest["files"]["personas"] = file_sha256(FINAL_PERSONAS_PATH)
        manifest["files"]["candidates"] = file_sha256(
            Path("data/datasets/finance-legal-mrc") / CANDIDATE_FILES["final"]
        )
    for run_name, is_neighbor_input in [(r, False) for r in arguments.plain_runs] + [
        (r, True) for r in arguments.neighbor_runs
    ]:
        inputs_path = export_run(
            run_name,
            arguments.set,
            is_neighbor_input,
            targets,
            resources,
            packer,
            arguments.runs_dir,
        )
        manifest["files"][f"{run_name}/inputs"] = file_sha256(inputs_path)
        manifest["files"][f"{run_name}/results"] = file_sha256(
            arguments.runs_dir / run_name / f"{arguments.set}.jsonl"
        )
        print(
            f"{run_name}: {inputs_path} sha256 {manifest['files'][f'{run_name}/inputs']['sha256']}",
            flush=True,
        )
    manifest_path = arguments.runs_dir / f"{arguments.set}-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


# 명령줄 인자를 읽는다.
# 예: main이 처음에 부른다.
def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--set", default="final", choices=["dev", "holdout", "final"])
    parser.add_argument(
        "--plain-runs",
        nargs="*",
        default=[],
        help="조각 5개를 그대로 넣은 실행(예: bm25)",
    )
    parser.add_argument(
        "--neighbor-runs", nargs="*", default=[], help="앞뒤 붙이기 실행(예: …-w1)"
    )
    parser.add_argument("--prompt", default=community_inputs.PROMPT)
    parser.add_argument("--i-confirm-frozen", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main()
