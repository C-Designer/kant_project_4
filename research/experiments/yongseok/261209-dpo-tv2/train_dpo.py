"""wonho tv2(단일 r=16 LoRA)를 시작점이자 reference로 삼아 DPO 학습을 수행한다.

핵심 설계 (Colab L4 22GB + 튜터 서빙 serve_team.py 호환):
- 고정 베이스: unsloth/Qwen3-14B-unsloth-bnb-4bit (46105e245750aad3be7fd1d81c21cb03a0e438ed)
- SFT를 merge하지 않는다. tv2 LoRA 어댑터를 동일 베이스 위에 두 이름으로 올린다:
    1) model_adapter_name="default"   (학습 대상, trainable)
    2) ref_adapter_name="reference"   (고정 기준, frozen — base가 아니라 tv2!)
- 본 학습 전 Step-0 sanity check로 default와 reference의 초기 로짓이 일치함을 검증한다.
- 저장 직전 model.set_adapter("default") -> model.delete_adapter("reference")로
  출력 폴더 루트에 단일 r=16 LoRA 어댑터 4종 파일만 남도록 저장하고 검증한다.

Colab L4 실행:
    python -X utf8 -m research.experiments.yongseok.261209-dpo-tv2.train_dpo \
        --sft-adapter /content/drive/MyDrive/dead-community/sft/member3-raft-tv2/adapter \
        --pairs /content/drive/MyDrive/dead-community/dpo-tv2/pairs/dpo_pairs.jsonl \
        --run-dir /content/drive/MyDrive/dead-community/dpo-tv2/run-r1
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from research.evaluation.evaluation import BASE_MODEL, BASE_REVISION, MAX_INPUT_TOKENS, MAX_OUTPUT_TOKENS
from scripts.freeze_splits import read_rows

REQUIRED_ADAPTER_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "tokenizer.json",
    "chat_template.jinja",
)


def validate_single_adapter_dir(adapter_dir: Path, expected_r: int = 16) -> dict:
    """튜터 serve_team.py 및 팀 evaluation.py가 읽을 수 있는 단일 r=16 LoRA 폴더인지 검증한다."""
    missing = [name for name in REQUIRED_ADAPTER_FILES if not (adapter_dir / name).is_file()]
    if missing:
        raise ValueError(f"필수 어댑터 파일 누락({adapter_dir}): {missing}")

    stray_dirs = [p.name for p in adapter_dir.iterdir() if p.is_dir() and p.name in ("default", "reference")]
    if stray_dirs:
        raise ValueError(f"단일 어댑터 폴더에 하위 어댑터 디렉터리가 남아 있다: {stray_dirs}")

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    actual_r = cfg.get("r")
    if actual_r != expected_r:
        raise ValueError(f"LoRA r={actual_r}가 예상값 {expected_r}와 다르다")

    weights_sha256 = hashlib.sha256((adapter_dir / "adapter_model.safetensors").read_bytes()).hexdigest()
    return {
        "adapter_dir": str(adapter_dir),
        "r": actual_r,
        "lora_alpha": cfg.get("lora_alpha"),
        "target_modules": cfg.get("target_modules"),
        "adapter_model_sha256": weights_sha256,
    }


def format_dpo_records(pair_rows: list[dict], tokenizer) -> list[dict]:
    """TRL DPOTrainer가 Qwen3 enable_thinking=False 템플릿과 정확히 일치하도록 텍스트를 조립한다."""
    records = []
    for row in pair_rows:
        prompt_text = tokenizer.apply_chat_template(
            row["prompt"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        chosen_text = row["chosen"][0]["content"].strip() + (tokenizer.eos_token or "<|im_end|>")
        rejected_text = row["rejected"][0]["content"].strip() + (tokenizer.eos_token or "<|im_end|>")
        records.append(
            {
                "id": row["id"],
                "prompt": prompt_text,
                "chosen": chosen_text,
                "rejected": rejected_text,
            }
        )
    return records


def verify_step0_reference_matches_default(model, tokenizer, sample_prompt: str) -> float:
    """학습 시작 전 default 어댑터와 reference 어댑터가 완전히 동일한 tv2 가중치인지 확인한다."""
    import torch

    inputs = tokenizer(sample_prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    model.eval()
    with torch.inference_mode():
        model.set_adapter("default")
        logits_default = model(**inputs).logits[:, -1, :].float()
        model.set_adapter("reference")
        logits_ref = model(**inputs).logits[:, -1, :].float()
    model.set_adapter("default")
    max_diff = float((logits_default - logits_ref).abs().max().item())
    if max_diff > 1e-2:
        raise RuntimeError(
            f"Step-0 검증 실패: default와 reference 로짓 차이={max_diff:.6f} (reference가 tv2가 아닐 수 있음)"
        )
    return max_diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DPO on top of wonho tv2 single r=16 LoRA")
    parser.add_argument("--sft-adapter", type=Path, required=True, help="시작점 tv2 어댑터 폴더")
    parser.add_argument("--pairs", type=Path, required=True, help="dpo_pairs.jsonl 경로")
    parser.add_argument("--run-dir", type=Path, required=True, help="출력 드라이브 폴더")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-steps", type=int, default=-1, help="테스트용(예: 2). 본 학습은 -1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    adapter_out = args.run_dir / "adapter"
    if adapter_out.exists():
        raise FileExistsError(f"이미 출력 어댑터가 존재한다: {adapter_out}")

    # 시작점 tv2 어댑터 검증
    sft_info = validate_single_adapter_dir(args.sft_adapter, expected_r=16)
    pair_rows = read_rows(args.pairs)
    if not pair_rows:
        raise ValueError(f"선호쌍이 비어 있다: {args.pairs}")
    pairs_sha = hashlib.sha256(args.pairs.read_bytes()).hexdigest()

    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoTokenizer, set_seed
    from trl import DPOConfig, DPOTrainer
    from unsloth import FastLanguageModel, PatchDPOTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU(Colab L4)가 필요하다.")

    PatchDPOTrainer()
    set_seed(args.seed)

    base, _ = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        revision=BASE_REVISION,
        max_seq_length=MAX_INPUT_TOKENS + MAX_OUTPUT_TOKENS,
        load_in_4bit=True,
        dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(args.sft_adapter), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 핵심: merge하지 않고 tv2 어댑터를 default(학습) + reference(고정) 두 슬롯으로 로드
    model = PeftModel.from_pretrained(
        base,
        str(args.sft_adapter),
        adapter_name="default",
        is_trainable=True,
    )
    model.load_adapter(str(args.sft_adapter), adapter_name="reference", is_trainable=False)
    for name, param in model.named_parameters():
        if ".reference." in name:
            param.requires_grad = False

    records = format_dpo_records(pair_rows, tokenizer)
    step0_diff = verify_step0_reference_matches_default(model, tokenizer, records[0]["prompt"])
    print(f"[Step-0 검증 통과] default vs reference(tv2) 최대 로짓 차이: {step0_diff:.6f}")

    model.train()
    model.set_adapter("default")
    train_ds = Dataset.from_list(records)

    dpo_args = DPOConfig(
        output_dir=str(args.run_dir / "checkpoints"),
        beta=args.beta,
        loss_type="sigmoid",
        model_adapter_name="default",
        ref_adapter_name="reference",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=0.01,
        max_grad_norm=1.0,
        optim="adamw_8bit",
        bf16=True,
        fp16=False,
        logging_steps=5,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        max_length=MAX_INPUT_TOKENS + MAX_OUTPUT_TOKENS,
        max_prompt_length=MAX_INPUT_TOKENS,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # ref_adapter_name="reference"를 사용하므로 별도 ref_model을 올리지 않음
        args=dpo_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
    )
    result = trainer.train()

    # 저장 직전 reference 어댑터를 제거해 단일 r=16 LoRA 어댑터만 루트에 저장한다.
    model.set_adapter("default")
    model.delete_adapter("reference")
    adapter_out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_out), safe_serialization=True)
    tokenizer.save_pretrained(str(adapter_out))
    dpo_info = validate_single_adapter_dir(adapter_out, expected_r=16)

    # 새 Colab 복원 검증용 비교 샘플 1건 생성(실습 4번과 동일 조건)
    FastLanguageModel.for_inference(model)
    sample_row = pair_rows[0]
    sample_ids = tokenizer.apply_chat_template(
        sample_row["prompt"],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        gen_out = model.generate(
            input_ids=sample_ids,
            attention_mask=torch.ones_like(sample_ids),
            do_sample=False,
            max_new_tokens=256,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    sample_answer = tokenizer.decode(gen_out[0][sample_ids.shape[1] :], skip_special_tokens=True).strip()
    comparison_record = {
        "id": sample_row["id"],
        "question": sample_row["question"],
        "messages": sample_row["prompt"],
        "input_tokens": int(sample_ids.shape[1]),
        "input_ids": sample_ids[0].tolist(),
        "dpo_answer": sample_answer,
        "generation": {"do_sample": False, "max_new_tokens": 256, "enable_thinking": False},
    }
    (args.run_dir / "comparison_sample.json").write_text(
        json.dumps(comparison_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    config_out = {
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "sft_start_adapter": sft_info,
        "dpo_output_adapter": dpo_info,
        "pairs_path": str(args.pairs),
        "pairs_sha256": pairs_sha,
        "num_pairs": len(pair_rows),
        "step0_max_logit_diff": step0_diff,
        "hyperparameters": {
            "beta": args.beta,
            "lr": args.lr,
            "epochs": args.epochs,
            "grad_accum": args.grad_accum,
            "warmup_ratio": args.warmup_ratio,
            "max_steps": args.max_steps,
            "seed": args.seed,
        },
        "metrics": result.metrics,
    }
    (args.run_dir / "config.json").write_text(
        json.dumps(config_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.run_dir / "train_log.json").write_text(
        json.dumps(trainer.state.log_history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(config_out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
