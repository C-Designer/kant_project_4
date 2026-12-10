"""Colab L4에서 wonho tv2 어댑터로 문항당 후보 K개(기본 4개)를 뽑는다.

Colab Pro에서 탭 2개(세션 2개)를 띄워 병렬 실행할 수 있도록 --shard 옵션을 지원한다.
    탭 1: python -X utf8 -m research.experiments.yongseok.261209-dpo-tv2.sample_candidates_colab \
              --inputs /content/drive/MyDrive/dead-community/dpo-tv2/dpo_inputs.jsonl \
              --adapter /content/drive/MyDrive/dead-community/sft/member3-raft-tv2/adapter \
              --output /content/drive/MyDrive/dead-community/dpo-tv2/candidates_shard0.jsonl \
              --shard 0/2
    탭 2: ... --output .../candidates_shard1.jsonl --shard 1/2

중단되어도 이미 저장된 문항 ID를 건너뛰고 이어서 실행한다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from research.evaluation.evaluation import BASE_MODEL, BASE_REVISION, MAX_INPUT_TOKENS, MAX_OUTPUT_TOKENS
from scripts.freeze_splits import read_rows


def parse_shard(spec: str) -> tuple[int, int]:
    parts = spec.split("/")
    if len(parts) != 2:
        raise ValueError(f"--shard는 '0/2' 형식이어야 한다: {spec}")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or not (0 <= idx < total):
        raise ValueError(f"잘못된 shard 범위: {spec}")
    return idx, total


def select_shard(rows: list[dict], shard_idx: int, num_shards: int, limit: int | None = None) -> list[dict]:
    sliced = rows[:limit] if limit is not None else rows
    return [r for i, r in enumerate(sliced) if i % num_shards == shard_idx]


def load_done_ids(output_path: Path) -> set[str]:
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


def _seed_for(qid: str) -> int:
    return int(hashlib.sha256(f"dpo-sample-v1:{qid}".encode("utf-8")).hexdigest()[:8], 16)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample on-policy tv2 candidates on Colab L4")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True, help="wonho tv2 adapter 디렉터리")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", default="0/1", help="병렬 세션용 샤드 (예: 0/2, 1/2)")
    parser.add_argument("--num-candidates", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="전체 중 앞 N문항만 대상(샤드 분할 전)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    shard_idx, num_shards = parse_shard(args.shard)
    all_rows = read_rows(args.inputs)
    target_rows = select_shard(all_rows, shard_idx, num_shards, limit=args.limit)
    done_ids = load_done_ids(args.output)
    pending = [r for r in target_rows if r["id"] not in done_ids]

    print(
        f"[shard {shard_idx}/{num_shards}] 대상 {len(target_rows)}문항 · "
        f"완료 {len(target_rows) - len(pending)} · 남음 {len(pending)}"
    )
    if not pending:
        print("이미 모든 문항이 완료되었다.")
        return

    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, set_seed
    from unsloth import FastLanguageModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU(Colab L4)가 필요하다.")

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
        for tok in ("<|im_end|>", "<|endoftext|>")
        if (tok_id := tokenizer.convert_tokens_to_ids(tok)) is not None and tok_id >= 0
    ]
    if not eos_ids:
        eos_ids = [tokenizer.eos_token_id]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    with args.output.open("a", encoding="utf-8", newline="\n") as out_f:
        for idx, row in enumerate(pending, 1):
            set_seed(_seed_for(row["id"]))
            input_ids = tokenizer.apply_chat_template(
                row["messages"],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_tensors="pt",
            ).to(model.device)
            prompt_len = input_ids.shape[1]
            if prompt_len > MAX_INPUT_TOKENS:
                print(
                    f"[skip over-budget] {row['id']}: 입력 {prompt_len}토큰 > 한도 {MAX_INPUT_TOKENS} "
                    "(자르지 않고 건너뜀)"
                )
                out_f.write(
                    json.dumps(
                        {
                            "id": row["id"],
                            "persona": row["persona"],
                            "gold_sid": row["gold_sid"],
                            "skipped": "over_budget",
                            "input_tokens": int(prompt_len),
                            "candidates": [],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                out_f.flush()
                continue

            with torch.inference_mode():
                outputs = model.generate(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    max_new_tokens=args.max_new_tokens,
                    num_return_sequences=args.num_candidates,
                    eos_token_id=eos_ids,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )

            cands = []
            for seq in outputs:
                gen_tokens = seq[prompt_len:]
                text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
                finished = len(gen_tokens) < args.max_new_tokens or int(gen_tokens[-1]) in eos_ids
                cands.append(
                    {
                        "text": text,
                        "tokens": int(len(gen_tokens)),
                        "finish_reason": "stop" if finished else "length",
                    }
                )

            out_f.write(
                json.dumps(
                    {"id": row["id"], "persona": row["persona"], "gold_sid": row["gold_sid"], "candidates": cands},
                    ensure_ascii=False,
                )
                + "\n"
            )
            out_f.flush()

            if idx % 10 == 0 or idx == len(pending):
                elapsed = time.monotonic() - started
                rate = idx / max(elapsed, 1e-6)
                eta_min = (len(pending) - idx) / max(rate, 1e-6) / 60
                print(
                    f"[shard {shard_idx}/{num_shards}] {idx}/{len(pending)} 완료 "
                    f"({rate:.2f} q/s, 예상 남은 시간 {eta_min:.1f}분)"
                )


if __name__ == "__main__":
    main()
