"""Colab L4에서 DPO 어댑터(단일 r=16 LoRA)로 dev 315문항(dev-gold.jsonl) 답변을 생성한다.

공용 research/evaluation/evaluation.py는 수정하지 않고, Colab의 최신 torch(2.14.1)에서도
동일한 생성 조건(greedy, enable_thinking=False, max_new_tokens=512, seed=42)과
동일한 출력 JSONL 스키마로 답을 생성해 review-sheet / tally와 바로 호환되게 한다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from research.evaluation.evaluation import (
    BASE_MODEL,
    BASE_REVISION,
    EOS_TOKENS,
    GENERATION_SETTINGS,
    MAX_INPUT_TOKENS,
    MAX_OUTPUT_TOKENS,
)
from scripts.freeze_splits import read_rows

DEFAULT_SHEET = Path("/content/drive/MyDrive/dead-community/evaluation/dev-gold.jsonl")
DEFAULT_SHEET_SHA256 = "77160923753eb5b82a94fa2abfb4b30916a63de1aff3ddf482de69a9a5c7d4db"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_done_ids(output_path: Path) -> set[str]:
    if not output_path.exists():
        return set()
    done: set[str] = set()
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                continue
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dev 315 answers for DPO adapter on Colab L4")
    parser.add_argument("--sheet", type=Path, default=DEFAULT_SHEET)
    parser.add_argument("--sheet-sha256", default=DEFAULT_SHEET_SHA256)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-name", default="yongseok/261209-dpo-tv2")
    parser.add_argument("--comparison-sample", type=Path, default=None)
    args = parser.parse_args()

    if not args.sheet.is_file():
        raise FileNotFoundError(f"시험지가 없다: {args.sheet}")
    actual_sha = _sha256_file(args.sheet)
    if actual_sha != args.sheet_sha256:
        raise ValueError(f"시험지 sha256 불일치: actual={actual_sha} expected={args.sheet_sha256}")

    sheet_rows = read_rows(args.sheet)
    done_ids = _load_done_ids(args.output)
    pending = [r for r in sheet_rows if r["id"] not in done_ids]
    print(f"[dev 평가] 시험지 {len(sheet_rows)}문항 (sha256 {actual_sha[:12]}…) · 완료 {len(done_ids)} · 남음 {len(pending)}")

    if not pending and args.comparison_sample is None:
        print("이미 모든 문항이 완료되었다.")
        return

    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, set_seed
    from unsloth import FastLanguageModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU(Colab L4)가 필요하다.")

    set_seed(GENERATION_SETTINGS["seed"])
    base, _ = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        revision=BASE_REVISION,
        max_seq_length=MAX_INPUT_TOKENS + MAX_OUTPUT_TOKENS,
        load_in_4bit=True,
        dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(args.adapter), local_files_only=True)
    model = PeftModel.from_pretrained(base, str(args.adapter))
    FastLanguageModel.for_inference(model)

    eos_ids = [
        tok_id
        for tok in EOS_TOKENS
        if (tok_id := tokenizer.convert_tokens_to_ids(tok)) is not None and tok_id >= 0
    ]
    if not eos_ids:
        eos_ids = [tokenizer.eos_token_id]

    if args.comparison_sample is not None and args.comparison_sample.is_file():
        rec = json.loads(args.comparison_sample.read_text(encoding="utf-8"))
        c_ids = tokenizer.apply_chat_template(
            rec["messages"],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
        ).to(model.device)
        if c_ids[0].tolist() != rec["input_ids"]:
            raise RuntimeError("comparison_sample.json input_ids 불일치!")
        with torch.inference_mode():
            c_out = model.generate(
                input_ids=c_ids,
                attention_mask=torch.ones_like(c_ids),
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                max_new_tokens=256,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        restored_ans = tokenizer.decode(c_out[0][c_ids.shape[1] :], skip_special_tokens=True).strip()
        matched = restored_ans == rec["dpo_answer"]
        print(f"[복원 검증] 일치={matched} (input_tokens={c_ids.shape[1]})")
        if not matched:
            print("  학습 직후:", rec["dpo_answer"])
            print("  복원 답변:", restored_ans)

    if not pending:
        print("모든 dev 문항이 이미 완료되어 종료한다.")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    with args.output.open("a", encoding="utf-8", newline="\n") as out_f:
        for idx, row in enumerate(pending, 1):
            input_ids = tokenizer.apply_chat_template(
                row["messages"],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=GENERATION_SETTINGS["enable_thinking"],
                return_tensors="pt",
            ).to(model.device)
            prompt_len = int(input_ids.shape[-1])
            if prompt_len > MAX_INPUT_TOKENS:
                raise ValueError(f"{row['id']}: 입력 {prompt_len}토큰이 한도 {MAX_INPUT_TOKENS} 초과")

            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    repetition_penalty=GENERATION_SETTINGS["repetition_penalty"],
                    max_new_tokens=MAX_OUTPUT_TOKENS,
                    eos_token_id=eos_ids,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
            new_ids = output_ids[0, prompt_len:].tolist()
            stop_reason = "eos" if (new_ids and new_ids[-1] in eos_ids) else "max_new_tokens"
            answer = tokenizer.decode(new_ids, skip_special_tokens=True).strip()

            out_f.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "model": args.model_name,
                        "persona": row["persona"],
                        "scored": row["scored"],
                        "input_tokens": prompt_len,
                        "output_tokens": len(new_ids),
                        "stop_reason": stop_reason,
                        "answer": answer,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            out_f.flush()

            if idx % 25 == 0 or idx == len(pending):
                elapsed = time.monotonic() - started
                rate = idx / max(elapsed, 1e-6)
                eta_min = (len(pending) - idx) / max(rate, 1e-6) / 60
                print(f"[dev 평가] {idx}/{len(pending)} 완료 ({rate:.2f} q/s, 예상 남은 시간 {eta_min:.1f}분)", flush=True)

    print(f"[dev 평가 완료] 파일: {args.output} · sha256: {_sha256_file(args.output)}")


if __name__ == "__main__":
    main()
