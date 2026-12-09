"""후보 1: Qwen3-Embedding을 학습 문서의 (질문, 정답 조각, 헷갈리는 오답 조각) 묶음으로 대조학습한다.
기본 모델·지시문·입력 길이는 공통 dense 값 그대로이고 가중치만 바뀐다. 학습 값은 config.yaml embedding_training."""

import argparse
import hashlib
import json
from pathlib import Path

from research.evaluation.run_dev import Inputs
from scripts.freeze_splits import read_rows

from .rag_data import build_index_texts, build_search_corpus, load_corpus
from .retrievers import load_embedding_model, to_query_prompt
from .settings import load_settings

# 8GB GPU(노트북 RTX 5060)용 메모리 절약 설정. float32 AdamW는 0.6B에서 약 9.6GB라 넘친다.
# Adafactor(1차 모멘트 없음)와 gradient checkpointing으로 줄이고, 미니 배치도 줄인다. 기록에 남긴다
MEMORY_PROFILES = {
    "default": {},
    "laptop_8gb": {
        "optimizer": "adafactor",
        "gradient_checkpointing": True,
        "mini_batch_size": 8,
    },
}


# 학습 묶음(조각 ID)을 실제 글로 바꿔 학습용 세 칸(anchor, positive, negative)을 만든다.
# 예: 맥락 문장 표를 넘기면 후보 3 색인과 같은 글로 학습한다.
def build_training_columns(
    triplets: list[dict], chunk_texts_by_id: dict[str, str]
) -> dict[str, list[str]]:
    return {
        "anchor": [triplet["anchor"] for triplet in triplets],
        "positive": [chunk_texts_by_id[t["positive_chunk_id"]] for t in triplets],
        "negative": [chunk_texts_by_id[t["negative_chunk_id"]] for t in triplets],
    }


# 학습을 돌리고 모델·학습 기록을 out_dir에 저장한다.
# 예: train_embedding_model(columns, settings, Path("/content/drive/.../tuned"), max_steps=None)
def train_embedding_model(
    training_columns: dict[str, list[str]],
    training: dict,
    settings,
    out_dir: Path,
    base_model: tuple[str, str | None],
    max_steps: int | None,
) -> dict:
    from datasets import Dataset  # 무거운 패키지라 Colab·점검 환경에서만 설치한다
    from sentence_transformers import SentenceTransformerTrainer

    dense_settings = settings.common["retrieval"]["dense"]
    model = load_embedding_model(
        base_model[0],
        revision=base_model[1],
        is_bfloat16=False,  # 가중치는 float32로 두고 계산만 bf16으로 섞는다
        max_input_tokens=training["max_input_tokens"],
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=_build_training_arguments(training, dense_settings, out_dir, max_steps),
        train_dataset=Dataset.from_dict(training_columns),
        loss=_build_loss(model, training),
    )
    trainer.train()
    model.save(str(out_dir / "model"))
    return _summarize_training(trainer, training_columns)


# config.yaml 값으로 학습 인자를 만든다. 질문(anchor)에만 공통 지시문을 붙인다(검색 때와 같게).
# 예: train_embedding_model이 부른다.
def _build_training_arguments(
    training: dict, dense_settings: dict, out_dir: Path, max_steps: int | None
):
    import torch  # 무거운 패키지라 Colab·점검 환경에서만 설치한다
    from sentence_transformers import SentenceTransformerTrainingArguments
    from sentence_transformers.training_args import BatchSamplers

    return SentenceTransformerTrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=training["epochs"],
        max_steps=max_steps or -1,
        per_device_train_batch_size=training["batch_size"],
        learning_rate=training["learning_rate"],
        warmup_ratio=training["warmup_ratio"],
        weight_decay=training["weight_decay"],
        bf16=training["bf16_autocast"]
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported(),  # CPU 점검·T4(bf16 미지원)에서는 끈다
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        prompts={"anchor": to_query_prompt(dense_settings["query_instruction"])},
        logging_steps=10,
        save_strategy="no",  # 학습이 끝난 상태만 쓴다(팀 SFT 규칙과 같게 중간 체크포인트를 고르지 않는다)
        seed=training["seed"],
        data_seed=training["seed"],
        report_to="none",
        optim=training.get("optimizer", "adamw_torch"),
        gradient_checkpointing=training.get("gradient_checkpointing", False),
    )


# 묶음 안 다른 문항의 정답까지 오답으로 쓰는 손실을 만든다. 메모리는 mini_batch씩 나눠 계산한다.
# 예: 배치 64를 L4 한 장에서 돌릴 때.
def _build_loss(model, training: dict):
    from sentence_transformers.losses import CachedMultipleNegativesRankingLoss

    if training["loss"] != "cached_multiple_negatives_ranking":
        raise ValueError(f"지원하지 않는 손실: {training['loss']}")
    return CachedMultipleNegativesRankingLoss(
        model, mini_batch_size=training["mini_batch_size"]
    )


# 학습 기록(스텝·손실)을 요약한다.
# 예: training-summary.json
def _summarize_training(trainer, training_columns: dict[str, list[str]]) -> dict:
    loss_logs = [log for log in trainer.state.log_history if "loss" in log]
    return {
        "examples": len(training_columns["anchor"]),
        "completed_steps": trainer.state.global_step,
        "first_loss": loss_logs[0]["loss"] if loss_logs else None,
        "last_loss": loss_logs[-1]["loss"] if loss_logs else None,
        "log_history": trainer.state.log_history,
    }


# 학습 묶음 파일을 읽고 sha256을 확인한 뒤 학습한다.
# 예: python -m research.experiments.jeongro.261208-learned-rag.train_embedding --out-dir <폴더>
def main() -> None:
    arguments = _parse_arguments()
    settings = load_settings()
    triplets_path = (
        arguments.triplets or settings.output_dir / "training" / "triplets.jsonl"
    )
    _check_triplets_sha256(triplets_path, arguments.triplets_sha256)
    search_corpus = build_search_corpus(load_corpus(), Inputs().tokenizer)
    context_sentences = _load_context_sentences(arguments.chunk_contexts)
    index_texts = build_index_texts(search_corpus, context_sentences)
    chunk_texts_by_id = {
        c.chunk_id: t for c, t in zip(search_corpus.chunks, index_texts)
    }
    training_columns = build_training_columns(
        read_rows(triplets_path), chunk_texts_by_id
    )
    base_model = _choose_base_model(settings, arguments.base_model)
    training = _apply_epochs(
        _apply_memory_profile(settings, arguments.memory_profile), arguments.epochs
    )
    summary = train_embedding_model(
        training_columns,
        training,
        settings,
        arguments.out_dir,
        base_model,
        arguments.max_steps,
    )
    summary.update(_describe_inputs(triplets_path, arguments, base_model))
    summary["memory_profile"] = arguments.memory_profile
    summary["training_values"] = training
    (arguments.out_dir / "training-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "log_history"}, ensure_ascii=False
        )
    )


# 명령줄 인자를 읽는다.
# 예: main이 처음에 부른다.
def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--triplets", type=Path, default=None)
    parser.add_argument("--triplets-sha256", default=None, help="주면 다를 때 멈춘다")
    parser.add_argument(
        "--chunk-contexts", type=Path, default=None, help="후보 3 글로 학습"
    )
    parser.add_argument("--base-model", default=None, help="점검용: 공통 모델 대신")
    parser.add_argument("--max-steps", type=int, default=None, help="점검용: 몇 스텝만")
    parser.add_argument(
        "--epochs", type=int, default=None, help="조정 실험: config 값 대신"
    )
    parser.add_argument(
        "--memory-profile",
        choices=sorted(MEMORY_PROFILES),
        default="default",
        help="8GB GPU면 laptop_8gb",
    )
    return parser.parse_args()


# config.yaml 학습 값에 메모리 설정을 덮어쓴 값을 돌려준다(원본 설정은 바꾸지 않는다).
# 예: 노트북 8GB에서 --memory-profile laptop_8gb
def _apply_memory_profile(settings, memory_profile: str) -> dict:
    training = dict(settings.experiment["embedding_training"])
    training.update(MEMORY_PROFILES[memory_profile])
    return training


# 조정 실험에서 epoch만 바꾼 학습 값을 돌려준다. 바꾼 값은 training-summary.json에 남는다.
# 예: --epochs 2
def _apply_epochs(training: dict, epochs: int | None) -> dict:
    if epochs is None:
        return training
    return {**training, "epochs": epochs}


# 학습 묶음 파일의 sha256이 기대값과 같은지 본다. 기대값이 없으면 넘어간다.
# 예: Colab에서 다시 만든 파일이 로컬과 같은지 확인할 때.
def _check_triplets_sha256(triplets_path: Path, expected_sha256: str | None) -> None:
    if expected_sha256 is None:
        return
    actual_sha256 = hashlib.sha256(triplets_path.read_bytes()).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"{triplets_path} sha256 {actual_sha256} ≠ 기대값 {expected_sha256}"
        )


# 맥락 문장 파일을 읽는다. 없으면 None(제목 본문으로 학습).
# 예: --chunk-contexts를 줬을 때.
def _load_context_sentences(chunk_contexts_path: Path | None) -> dict[str, str] | None:
    if chunk_contexts_path is None:
        return None
    rows = read_rows(chunk_contexts_path)
    return {row["chunk_id"]: row["context_sentence"] for row in rows}


# 학습 시작 모델(이름, 리비전)을 고른다. 덮어쓰기가 있으면 리비전은 비운다.
# 예: 점검 때 작은 모델로 바꿀 때.
def _choose_base_model(settings, override: str | None) -> tuple[str, str | None]:
    if override:
        return override, None
    dense_settings = settings.common["retrieval"]["dense"]
    return dense_settings["model"], dense_settings["revision"]


# 학습 입력을 기록한다.
# 예: training-summary.json에 함께 남긴다.
def _describe_inputs(
    triplets_path: Path,
    arguments: argparse.Namespace,
    base_model: tuple[str, str | None],
) -> dict:
    return {
        "triplets_path": str(triplets_path),
        "triplets_sha256": hashlib.sha256(triplets_path.read_bytes()).hexdigest(),
        "chunk_contexts": str(arguments.chunk_contexts)
        if arguments.chunk_contexts
        else None,
        "base_model": base_model[0],
        "base_revision": base_model[1],
    }


if __name__ == "__main__":
    main()
