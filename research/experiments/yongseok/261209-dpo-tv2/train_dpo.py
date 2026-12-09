"""wonho tv2(단일 r=16 LoRA)를 시작점이자 reference로 삼아 DPO 학습을 수행한다.

핵심 설계 (Colab L4 22GB + Unsloth 2025.10.12 + 튜터 서빙 serve_team.py 호환):
- 고정 베이스: unsloth/Qwen3-14B-unsloth-bnb-4bit (46105e245750aad3be7fd1d81c21cb03a0e438ed)
- SFT를 merge하지 않는다. Unsloth FastLanguageModel의 multi-adapter 스위칭 버그를 피하기 위해
  tv2 단일 어댑터만 올린 상태에서:
    1) Phase 1: tv2 활성 상태로 모든 쌍의 ref_chosen_logps / ref_rejected_logps를 사전 계산
       + Step-0 검증으로 동일 입력 재계산 오차가 0임을 확인 (reference == tv2 보장)
    2) Phase 2: 동일 단일 tv2 어댑터 위에서 2-pass exact DPO gradient로 1-epoch 학습
    3) Phase 3: 루트에 단일 r=16 LoRA 4종 파일 저장·검증 + comparison_sample.json 생성

Colab L4 실행:
    python -X utf8 -m research.experiments.yongseok.261209-dpo-tv2.train_dpo \
        --sft-adapter /content/drive/MyDrive/adapter \
        --pairs /content/drive/MyDrive/dead-community/dpo-tv2/pairs/dpo_pairs.jsonl \
        --run-dir /content/drive/MyDrive/dead-community/dpo-tv2/run-r1 \
        --grad-accum 4
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import random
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
    """Qwen3 enable_thinking=False 채팅 템플릿과 일치하도록 prompt/chosen/rejected 텍스트를 조립한다."""
    records = []
    for row in pair_rows:
        prompt_text = tokenizer.apply_chat_template(
            row["prompt"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        eos = tokenizer.eos_token or "<|im_end|>"
        chosen_text = row["chosen"][0]["content"].strip() + eos
        rejected_text = row["rejected"][0]["content"].strip() + eos
        records.append(
            {
                "id": row["id"],
                "prompt": prompt_text,
                "chosen": chosen_text,
                "rejected": rejected_text,
            }
        )
    return records


def dpo_step_loss_and_grad_scale(
    pi_c: float, pi_r: float, ref_c: float, ref_r: float, beta: float
) -> tuple[float, float, float, float, float]:
    """DPO sigmoid 손실과 pi_c에 대한 정확한 미분 계수(grad_scale = dL/dpi_c, dL/dpi_r = -grad_scale)를 계산한다."""
    chosen_reward = beta * (pi_c - ref_c)
    rejected_reward = beta * (pi_r - ref_r)
    margin = chosen_reward - rejected_reward
    if margin >= 0.0:
        z = math.exp(-margin)
        loss = math.log1p(z)
        sig_neg = z / (1.0 + z)
    else:
        z = math.exp(margin)
        loss = -margin + math.log1p(z)
        sig_neg = 1.0 / (1.0 + z)
    grad_scale = -beta * sig_neg
    return loss, grad_scale, chosen_reward, rejected_reward, margin


def sequence_logp(model, input_ids, prompt_len: int):
    """단일 시퀀스(batch=1)의 응답 토큰 전체 log-probability 합을 계산한다."""
    import torch
    import torch.nn.functional as F

    logits = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids)).logits
    shift_logits = logits[:, prompt_len - 1 : -1, :].float().squeeze(0)
    target_ids = input_ids[:, prompt_len:].squeeze(0)
    return -F.cross_entropy(shift_logits, target_ids, reduction="sum")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DPO on top of wonho tv2 single r=16 LoRA")
    parser.add_argument("--sft-adapter", type=Path, required=True, help="시작점 tv2 어댑터 폴더")
    parser.add_argument("--pairs", type=Path, required=True, help="dpo_pairs.jsonl 경로")
    parser.add_argument("--run-dir", type=Path, required=True, help="출력 드라이브 폴더")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-steps", type=int, default=-1, help="테스트용(예: 2). 본 학습은 -1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    adapter_out = args.run_dir / "adapter"
    if adapter_out.exists():
        raise FileExistsError(f"이미 출력 어댑터가 존재한다: {adapter_out}")

    sft_info = validate_single_adapter_dir(args.sft_adapter, expected_r=16)
    pair_rows = read_rows(args.pairs)
    if not pair_rows:
        raise ValueError(f"선호쌍이 비어 있다: {args.pairs}")
    pairs_sha = hashlib.sha256(args.pairs.read_bytes()).hexdigest()

    import bitsandbytes as bnb
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup, set_seed
    from unsloth import FastLanguageModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU(Colab L4)가 필요하다.")

    set_seed(args.seed)
    max_seq_len = MAX_INPUT_TOKENS + MAX_OUTPUT_TOKENS

    base, _ = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        revision=BASE_REVISION,
        max_seq_length=max_seq_len,
        load_in_4bit=True,
        dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(args.sft_adapter), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 핵심: merge하지 않고 tv2 단일 LoRA 어댑터만 로드 (Unsloth multi-adapter 스위칭 버그 원천 차단)
    model = PeftModel.from_pretrained(base, str(args.sft_adapter), is_trainable=True)

    records = format_dpo_records(pair_rows, tokenizer)
    tokenized_items = []
    for rec in records:
        p_ids = tokenizer.encode(rec["prompt"], add_special_tokens=False)
        c_ids = tokenizer.encode(rec["prompt"] + rec["chosen"], add_special_tokens=False)
        r_ids = tokenizer.encode(rec["prompt"] + rec["rejected"], add_special_tokens=False)
        if len(p_ids) > MAX_INPUT_TOKENS or len(c_ids) > max_seq_len or len(r_ids) > max_seq_len:
            continue
        if len(c_ids) <= len(p_ids) or len(r_ids) <= len(p_ids):
            continue
        tokenized_items.append(
            {
                "id": rec["id"],
                "prompt_len": len(p_ids),
                "chosen_ids": torch.tensor([c_ids], dtype=torch.long),
                "rejected_ids": torch.tensor([r_ids], dtype=torch.long),
            }
        )

    if not tokenized_items:
        raise RuntimeError("토큰 길이 조건을 만족하는 선호쌍이 없다.")

    # Phase 1: tv2 어댑터가 켜진 상태로 reference log-probs 사전 계산
    model.eval()
    with torch.inference_mode():
        for item in tokenized_items:
            c_dev = item["chosen_ids"].to(model.device)
            r_dev = item["rejected_ids"].to(model.device)
            item["ref_c"] = float(sequence_logp(model, c_dev, item["prompt_len"]).item())
            item["ref_r"] = float(sequence_logp(model, r_dev, item["prompt_len"]).item())

        # Step-0 검증: 동일 tv2 가중치 재계산 오차가 0인지 확인
        c0_chk = float(
            sequence_logp(model, tokenized_items[0]["chosen_ids"].to(model.device), tokenized_items[0]["prompt_len"]).item()
        )
        r0_chk = float(
            sequence_logp(
                model, tokenized_items[0]["rejected_ids"].to(model.device), tokenized_items[0]["prompt_len"]
            ).item()
        )
        step0_diff = max(abs(c0_chk - tokenized_items[0]["ref_c"]), abs(r0_chk - tokenized_items[0]["ref_r"]))
        if step0_diff > 1e-4:
            raise RuntimeError(f"Step-0 검증 실패: tv2 ref_logps 재계산 차이={step0_diff:.6f}")

    print(f"[Step-0 검증 통과] tv2 precomputed ref_logps 일치 (diff={step0_diff:.6f}, 쌍 {len(tokenized_items)}개)")
    torch.cuda.empty_cache()

    # Phase 2: 단일 어댑터 exact 2-pass DPO 학습
    FastLanguageModel.for_training(model)
    model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    gc_func = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
    for mod in model.modules():
        if getattr(mod, "gradient_checkpointing", False) and not hasattr(mod, "_gradient_checkpointing_func"):
            mod._gradient_checkpointing_func = gc_func
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("학습 가능한 LoRA 파라미터가 없다.")

    num_epochs = max(1, math.ceil(args.epochs))
    steps_per_epoch = math.ceil(len(tokenized_items) / args.grad_accum)
    total_steps = steps_per_epoch * num_epochs
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(1, int(total_steps * args.warmup_ratio)) if total_steps > 1 else 0

    optimizer = bnb.optim.AdamW8bit(trainable_params, lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    optimizer.zero_grad()

    log_history: list[dict] = []
    global_step = 0
    stop_early = False

    for epoch in range(num_epochs):
        if stop_early:
            break
        epoch_items = list(tokenized_items)
        random.Random(args.seed + epoch).shuffle(epoch_items)
        if args.epochs < 1.0:
            keep = max(1, int(len(epoch_items) * args.epochs))
            epoch_items = epoch_items[:keep]

        for start in range(0, len(epoch_items), args.grad_accum):
            batch = epoch_items[start : start + args.grad_accum]
            accum_denom = len(batch)
            step_losses, step_rc, step_rr, step_margins, step_accs = [], [], [], [], []

            for item in batch:
                c_dev = item["chosen_ids"].to(model.device)
                r_dev = item["rejected_ids"].to(model.device)
                p_len = item["prompt_len"]

                model.eval()
                with torch.no_grad():
                    c0 = float(sequence_logp(model, c_dev, p_len).item())
                    r0 = float(sequence_logp(model, r_dev, p_len).item())
                loss, grad_scale, r_c, r_r, margin = dpo_step_loss_and_grad_scale(
                    c0, r0, item["ref_c"], item["ref_r"], args.beta
                )
                if not math.isfinite(loss):
                    raise RuntimeError(f"Non-finite DPO loss at step {global_step + 1}: {loss}")

                # 2-pass exact gradient accumulation (L4 VRAM 절반 수준 유지)
                model.train()
                pi_c = sequence_logp(model, c_dev, p_len)
                ((grad_scale / accum_denom) * pi_c).backward()
                del pi_c

                pi_r = sequence_logp(model, r_dev, p_len)
                ((-grad_scale / accum_denom) * pi_r).backward()
                del pi_r

                step_losses.append(loss)
                step_rc.append(r_c)
                step_rr.append(r_r)
                step_margins.append(margin)
                step_accs.append(1.0 if margin > 0.0 else 0.0)

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1

            entry = {
                "step": global_step,
                "epoch": round(epoch + min(1.0, (start + len(batch)) / len(epoch_items)), 4),
                "loss": round(sum(step_losses) / len(step_losses), 6),
                "rewards/chosen": round(sum(step_rc) / len(step_rc), 6),
                "rewards/rejected": round(sum(step_rr) / len(step_rr), 6),
                "rewards/margins": round(sum(step_margins) / len(step_margins), 6),
                "rewards/accuracies": round(sum(step_accs) / len(step_accs), 4),
                "grad_norm": round(grad_norm, 4),
                "lr": float(scheduler.get_last_lr()[0]),
            }
            log_history.append(entry)
            print(
                f"[step {global_step}/{total_steps}] loss={entry['loss']:.4f} "
                f"margin={entry['rewards/margins']:+.4f} acc={entry['rewards/accuracies']:.2f} "
                f"grad_norm={entry['grad_norm']:.3f} lr={entry['lr']:.2e}"
            )

            if args.max_steps > 0 and global_step >= args.max_steps:
                stop_early = True
                break

    # Phase 3: 단일 r=16 LoRA 어댑터 저장 및 검증
    args.run_dir.mkdir(parents=True, exist_ok=True)
    adapter_out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_out), safe_serialization=True)
    tokenizer.save_pretrained(str(adapter_out))
    dpo_info = validate_single_adapter_dir(adapter_out, expected_r=16)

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

    final_metrics = log_history[-1] if log_history else {}
    config_out = {
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "mode": "single_adapter_precomputed_tv2_ref_logps",
        "sft_start_adapter": sft_info,
        "dpo_output_adapter": dpo_info,
        "pairs_path": str(args.pairs),
        "pairs_sha256": pairs_sha,
        "num_pairs": len(tokenized_items),
        "step0_max_logp_diff": step0_diff,
        "total_steps": global_step,
        "hyperparameters": {
            "beta": args.beta,
            "lr": args.lr,
            "epochs": args.epochs,
            "grad_accum": args.grad_accum,
            "warmup_ratio": args.warmup_ratio,
            "max_steps": args.max_steps,
            "seed": args.seed,
        },
        "final_metrics": final_metrics,
    }
    (args.run_dir / "config.json").write_text(
        json.dumps(config_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.run_dir / "train_log.json").write_text(
        json.dumps(log_history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(config_out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
