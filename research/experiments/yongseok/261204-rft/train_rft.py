"""RFT 학습(Colab L4). 공통 스펙(research-spec.md 2절)의 학습 값을 모두 여기에 직접 적는다.

    python -m research.experiments.yongseok.261204-rft.train_rft \
        --train /content/drive/MyDrive/dead-community/sft/member1-rft-r1/train.jsonl \
        --run-dir /content/drive/MyDrive/dead-community/sft/member1-rft-r1

같은 명령을 다시 실행하면 최신 체크포인트부터 이어 간다. 끝나면 run-dir에
adapter/, checkpoints/, train_log.json, config.json이 남는다.
"""
import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rft_filter import LIMITS  # noqa: E402

from scripts.freeze_splits import read_rows  # noqa: E402

BASE_MODEL = "unsloth/Qwen3-14B-unsloth-bnb-4bit"
BASE_REVISION = "46105e245750aad3be7fd1d81c21cb03a0e438ed"
SHARED_IDS = Path("research/training/shared-sft-ids.jsonl")
MAX_INPUT_TOKENS, MAX_NEW_TOKENS, MAX_SEQ_LENGTH = 3584, 512, 4096
LORA = {
    "r": 16, "lora_alpha": 32, "lora_dropout": 0, "bias": "none",
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "use_rslora": False, "use_gradient_checkpointing": "unsloth", "random_state": 42,
}
TRAINING = {
    "num_train_epochs": 1, "per_device_train_batch_size": 1, "gradient_accumulation_steps": 8,
    "learning_rate": 2e-4, "optim": "adamw_8bit", "lr_scheduler_type": "linear", "warmup_ratio": 0.03,
    "weight_decay": 0.01, "max_grad_norm": 1.0, "bf16": True, "seed": 42, "data_seed": 42,
    "logging_steps": 10, "save_strategy": "steps", "save_steps": 50, "save_total_limit": 3,
    "eval_strategy": "no", "report_to": "none",
}
# RFT 고유 값(sample_candidates.py·rft_filter.py와 같게). 실행마다 바꾼 값은 research-spec.md 4절에 적는다.
METHOD = {
    "name": "RFT", "prompt": "prompts/qa.yaml", "passages": "gold_only", "candidates_per_question": 4,
    "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": MAX_NEW_TOKENS,
                 "seed": "42:<문항 ID>"},
    "filter": LIMITS,
    "all_candidates_fail": "reference_answer",  # 후보 4개가 모두 떨어지면 기존 정답 구절로 학습
}


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def load_train(path):
    rows = read_rows(path)
    ids = [r["id"] for r in rows]
    shared = {r.get("id") or r["question_id"] for r in read_rows(SHARED_IDS)}
    # r3부터 같은 문항을 한 번 더 넣을 때는 "train:123#2"처럼 쓴다. #앞은 공용 1,658 ID여야 한다.
    if len(set(ids)) != len(ids) or not {i.split("#")[0] for i in ids} <= shared:
        raise ValueError("train.jsonl IDs must be unique and come from the shared 1,658 list")
    return rows


def to_example(tokenizer, row):
    """답(assistant) 토큰에만 loss를 둔다. 길이 한도를 넘으면 자르지 않고 멈춘다."""
    messages = row["messages"]
    prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False,
                                         enable_thinking=False)
    pre = tokenizer.encode(prefix, add_special_tokens=False)
    ids = tokenizer.encode(full, add_special_tokens=False)
    if ids[:len(pre)] != pre or len(ids) == len(pre):
        raise ValueError(f"Invalid assistant span for {row['id']}")
    if len(pre) > MAX_INPUT_TOKENS or len(ids) - len(pre) > MAX_NEW_TOKENS or len(ids) > MAX_SEQ_LENGTH:
        raise ValueError(f"{row['id']} exceeds the length limits; rebuild train.jsonl")
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(pre) + ids[len(pre):]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True, help="build_train이 만든 train.jsonl")
    parser.add_argument("--run-dir", type=Path, required=True, help="드라이브 sft/member1-rft-r<k> 폴더")
    args = parser.parse_args()
    run_dir = args.run_dir
    if (run_dir / "adapter").exists():
        raise FileExistsError(run_dir / "adapter")
    rows = load_train(args.train)
    config = {
        "base_model": BASE_MODEL, "base_revision": BASE_REVISION, "source_revision": git_revision(),
        "train": str(args.train), "train_sha256": file_sha256(args.train), "train_examples": len(rows),
        "max_input_tokens": MAX_INPUT_TOKENS, "max_new_tokens": MAX_NEW_TOKENS, "max_seq_length": MAX_SEQ_LENGTH,
        "loss": "assistant tokens only", "packing": False, "dora": False,
        "lora": LORA, "training": TRAINING, "method": METHOD,
    }
    config_path = run_dir / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"{config_path} differs from this run. Use a new --run-dir")
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    from unsloth import FastLanguageModel  # Colab에만 있다. transformers보다 먼저 불러야 한다
    import torch
    from transformers import Trainer, TrainingArguments, set_seed
    from transformers.trainer_utils import get_last_checkpoint

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A bf16 CUDA runtime (Colab L4) is required.")
    set_seed(42)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL, revision=BASE_REVISION, max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True, dtype=torch.bfloat16)
    model = FastLanguageModel.get_peft_model(model, **LORA)
    peft_config = model.peft_config["default"]
    if peft_config.use_dora or peft_config.use_rslora:
        raise RuntimeError("DoRA and rsLoRA must stay off")
    examples = [to_example(tokenizer, row) for row in rows]
    first = examples[0]
    print(f"학습 예시 {len(examples)}개 · 첫 예시 {rows[0]['id']}의 정답 토큰:",
          tokenizer.decode([t for t in first["labels"] if t != -100]), flush=True)

    checkpoints = run_dir / "checkpoints"
    trainer = Trainer(model=model, train_dataset=examples,
                      args=TrainingArguments(output_dir=str(checkpoints), **TRAINING))
    previous = get_last_checkpoint(str(checkpoints)) if checkpoints.is_dir() else None
    result = trainer.train(resume_from_checkpoint=previous)
    if not math.isfinite(result.metrics["train_loss"]):
        raise RuntimeError(f"train_loss is not finite: {result.metrics['train_loss']}")
    log = {"global_step": trainer.state.global_step, "metrics": result.metrics,
           "log_history": trainer.state.log_history}
    (run_dir / "train_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    model.save_pretrained(str(run_dir / "adapter"))
    tokenizer.save_pretrained(str(run_dir / "adapter"))
    print(f"완료 step {trainer.state.global_step} · train_loss {result.metrics['train_loss']:.4f} · "
          f"{run_dir / 'adapter'}", flush=True)


if __name__ == "__main__":
    main()
