"""리랭커(Qwen3-Reranker-0.6B)를 train 문서(학습용 80%) 질문으로 학습한다. 임베딩 학습과 같은 문서만 쓴다(홀드아웃·dev·final은 안 씀).
질문마다 정답 조각 1개와, 학습한 임베딩 하이브리드가 실제로 올리는 헷갈리는 오답 조각 몇 개를 한 묶음으로 보고
정답 조각의 yes 점수가 가장 높아지게 가중치를 고친다(묶음 안 소프트맥스 교차 엔트로피). 점수 계산은 평가와 같은 공식 템플릿이다."""

import argparse
import gc
import json
import random
import time
from pathlib import Path

from research.evaluation.run_dev import Inputs

from .rag_data import (
    Chunk,
    Question,
    SearchCorpus,
    build_search_corpus,
    find_answer_chunk,
    load_corpus,
    load_questions,
    split_train_documents,
)
from .retrievers import Qwen3Reranker
from .run_rag import SearchResources, retrieve
from .settings import EmbeddingVariant, list_run_specs, load_settings

MINED_FILE_NAME = "mined-negatives.jsonl"


# 후보 조각에서 학습용 오답을 고른다. 정답 지문의 조각, 정답 구절이 든 조각, 학습용 문서 밖 조각은 뺀다(순위 순).
# 예: 학습한 하이브리드 후보 20개 중 위에서부터 3개.
def choose_negatives(
    candidate_chunks: list[Chunk],
    question: Question,
    fit_doc_ids: set[str],
    count: int,
) -> list[Chunk]:
    negatives = []
    for chunk in candidate_chunks:
        if chunk.context_id == question.context_id:
            continue
        if question.answer_text in chunk.text:
            continue  # 같은 답이 든 조각은 오답이 아니다
        if chunk.doc_id not in fit_doc_ids:
            continue  # 홀드아웃·dev 문서 글은 학습에 안 쓴다
        negatives.append(chunk)
        if len(negatives) == count:
            break
    return negatives


# 질문 하나의 학습 묶음을 만든다. 첫 글이 정답 조각이고 나머지가 오답이다. 정답 조각·오답이 없으면 None.
# 예: {"question": …, "documents": [정답, 오답1, 오답2, 오답3]}
def build_group(
    question: Question,
    candidate_chunks: list[Chunk],
    search_corpus: SearchCorpus,
    index_text_by_id: dict[str, str],
    fit_doc_ids: set[str],
    count: int,
) -> dict | None:
    positive = find_answer_chunk(question, search_corpus)
    if positive is None:
        return None
    negatives = choose_negatives(candidate_chunks, question, fit_doc_ids, count)
    if not negatives:
        return None
    return {
        "id": question.question_id,
        "question": question.question,
        "documents": [index_text_by_id[c.chunk_id] for c in [positive, *negatives]],
    }


# 묶음 하나의 손실(정답이 0번인 소프트맥스 교차 엔트로피)을 계산한다. 점수는 마지막 자리 yes−no 로짓이다.
# 예: 학습 반복마다 부른다.
def group_loss(reranker: Qwen3Reranker, group: dict, torch):
    input_ids = [
        reranker.to_input_ids(group["question"], d) for d in group["documents"]
    ]
    padded = reranker.tokenizer.pad(
        {"input_ids": input_ids}, padding=True, return_tensors="pt"
    ).to(reranker.model.device)
    use_bf16 = reranker.model.device.type == "cuda"
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        last_logits = reranker.model(**padded, logits_to_keep=1).logits[:, -1, :]
    no_and_yes = last_logits[:, [reranker.no_token_id, reranker.yes_token_id]].float()
    scores = (no_and_yes[:, 1] - no_and_yes[:, 0]).unsqueeze(0)
    target = torch.zeros(1, dtype=torch.long, device=scores.device)
    return torch.nn.functional.cross_entropy(scores, target)


# 학습용 질문마다 학습한 하이브리드 후보를 뽑아 오답 묶음을 만든다. 만든 묶음은 파일에 남겨 다시 쓴다.
# 예: main이 학습 전에 부른다(임베딩을 쓰고 나서 GPU에서 내린다).
def mine_groups(
    arguments, settings, search_corpus, fit_questions, fit_doc_ids
) -> list[dict]:
    mined_path = arguments.out_dir / MINED_FILE_NAME
    if mined_path.is_file():
        print(f"오답 묶음 다시 씀: {mined_path}", flush=True)
        return [
            json.loads(line)
            for line in mined_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    run_spec = {spec.name: spec for spec in list_run_specs(settings)}["tuned_hybrid"]
    resources = SearchResources(
        settings,
        search_corpus,
        {EmbeddingVariant.TUNED: (str(arguments.tuned_model), None)},
        None,
    )
    index_texts = resources.get_index_texts(False)
    index_text_by_id = {
        c.chunk_id: t for c, t in zip(search_corpus.chunks, index_texts)
    }
    count = settings.experiment["reranker_training"]["negatives_per_question"]
    groups, started_at = [], time.perf_counter()
    for number, question in enumerate(fit_questions, start=1):
        candidates = retrieve(run_spec, question.question, resources)
        candidate_chunks = [search_corpus.chunks[c.index] for c in candidates]
        group = build_group(
            question,
            candidate_chunks,
            search_corpus,
            index_text_by_id,
            fit_doc_ids,
            count,
        )
        if group is not None:
            groups.append(group)
        if number % 500 == 0:
            print(
                f"  오답 찾기 {number}/{len(fit_questions)} ({time.perf_counter() - started_at:.0f}초)",
                flush=True,
            )
    resources._release_dense_retrievers()  # 리랭커 학습 전에 임베딩을 GPU에서 내린다
    del resources
    gc.collect()
    arguments.out_dir.mkdir(parents=True, exist_ok=True)
    with open(mined_path, "w", encoding="utf-8", newline="\n") as stream:
        stream.writelines(
            json.dumps(group, ensure_ascii=False) + "\n" for group in groups
        )
    return groups


# 리랭커를 학습해 <out-dir>/model에 저장하고 학습 기록을 남긴다.
# 예: python -m research.experiments.jeongro.261208-learned-rag.train_reranker
#     --tuned-model outputs/.../tuned/model --out-dir outputs/.../tuned-reranker
def main() -> None:
    import torch
    from transformers import get_linear_schedule_with_warmup
    from transformers.optimization import Adafactor

    arguments = _parse_arguments()
    settings = load_settings()
    values = settings.experiment["reranker_training"]
    random.seed(values["seed"])
    torch.manual_seed(values["seed"])
    search_corpus = build_search_corpus(load_corpus(), Inputs().tokenizer)
    holdout_ratio = settings.experiment["embedding_training"]["holdout_ratio"]
    fit_questions, _ = split_train_documents(load_questions("train"), holdout_ratio)
    fit_doc_ids = {question.doc_id for question in fit_questions}
    groups = mine_groups(arguments, settings, search_corpus, fit_questions, fit_doc_ids)
    if arguments.max_groups:
        groups = groups[: arguments.max_groups]
    print(f"학습 묶음 {len(groups)}개(질문 {len(fit_questions)}개 중)", flush=True)

    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    reranker_settings = settings.common["retrieval"]["reranker"]
    reranker = Qwen3Reranker(
        reranker_settings["model"],
        instruction=settings.common["retrieval"]["dense"]["query_instruction"],
        revision=reranker_settings["revision"],
        settings={
            "max_input_tokens": reranker_settings["max_input_tokens"],
            "batch_size": 8,
            "is_bfloat16": False,
        },
    )
    model = reranker.model
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.train()
    accumulation = values["accumulation_groups"]
    total_steps = max(1, len(groups) * values["epochs"] // accumulation)
    optimizer = Adafactor(
        model.parameters(),
        lr=values["learning_rate"],
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * values["warmup_ratio"]), total_steps
    )
    losses, started_at = [], time.perf_counter()
    for epoch in range(values["epochs"]):
        random.Random(values["seed"] + epoch).shuffle(groups)
        for number, group in enumerate(groups, start=1):
            loss = group_loss(reranker, group, torch)
            (loss / accumulation).backward()
            losses.append(float(loss))
            if number % accumulation == 0 or number == len(groups):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if number % 200 == 0:
                recent = sum(losses[-200:]) / len(losses[-200:])
                print(
                    f"  epoch {epoch + 1} 묶음 {number}/{len(groups)} 손실 {recent:.3f} ({time.perf_counter() - started_at:.0f}초)",
                    flush=True,
                )
    model.eval()
    model.config.use_cache = True
    model_dir = arguments.out_dir / "model"
    model.save_pretrained(model_dir)
    reranker.tokenizer.save_pretrained(model_dir)
    summary = {
        "groups": len(groups),
        "documents_per_group": 1 + values["negatives_per_question"],
        "training_values": values,
        "first_200_loss": round(sum(losses[:200]) / max(1, len(losses[:200])), 4),
        "last_200_loss": round(sum(losses[-200:]) / max(1, len(losses[-200:])), 4),
        "seconds": round(time.perf_counter() - started_at, 1),
        "base_model": f"{reranker_settings['model']}@{reranker_settings['revision']}",
    }
    (arguments.out_dir / "training-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


# 명령줄 인자를 읽는다.
# 예: main이 처음에 부른다.
def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tuned-model", type=Path, required=True, help="오답을 뽑을 학습한 임베딩 폴더"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--max-groups", type=int, default=None, help="점검용으로 묶음 수를 줄일 때"
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
