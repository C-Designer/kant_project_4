"""기본 모델 Endpoint에서 문항마다 후보 답 k개를 뽑는다. 저장소 루트에서 실행한다.

로컬 .env에 HF_ENDPOINT_URL과 HF_TOKEN이 있어야 한다. 성공한 문항부터 저장하고, 다시 실행하면 이어서 뽑는다.
샘플링 값은 Qwen3 비사고(non-thinking) 모드 권장값이다(temperature 0.7, top_p 0.8, top_k 20).
최대 출력은 공통 스펙의 512토큰이다. seed는 문항별 '42:<문항 ID>'에서 만든다(공통 스펙 seed 규칙).
temperature 0.7 생성은 seed만으로 완전히 재현되지 않을 수 있어서 candidates.jsonl을 그대로 보관한다.

  python -m research.experiments.yongseok.261204-rft.sample_candidates --limit 40 --workers 4   # 시험 실행
  python -m research.experiments.yongseok.261204-rft.sample_candidates --workers 4              # 전체
"""
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from dotenv import load_dotenv

from scripts.freeze_splits import read_rows

OUT = Path("outputs/rft")
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
MAX_NEW_TOKENS = 512


def seed(*parts):
    """'42:<문항 ID>'(후보를 하나씩 뽑을 때는 '42:<문항 ID>:<번호>')를 Endpoint가 받는 정수로 바꾼다."""
    return int.from_bytes(hashlib.sha256(":".join(("42", *parts)).encode("utf-8")).digest()[:4], "big")


def post(client, url, payload, rid):
    retry_until = time.monotonic() + 300
    while True:
        response = client.post(url, json=payload)
        if response.status_code not in (429, 502, 503, 504) or time.monotonic() >= retry_until:
            break
        retry = response.headers.get("retry-after", "")
        time.sleep(min(max(1, int(retry)) if retry.isdigit() else 45, max(0, retry_until - time.monotonic())))
    if response.status_code != 200:
        raise RuntimeError(f"{rid}: HTTP {response.status_code} {response.text[:200]}. Completed rows can be resumed.")
    return response.json()["choices"]


def sample(client, url, model, k, row):
    seeds = [seed(row["id"])]
    payload = {"model": model, "messages": row["messages"], "chat_template_kwargs": {"enable_thinking": False},
               "max_tokens": MAX_NEW_TOKENS, "n": k, "seed": seeds[0], "repetition_penalty": 1,
               "frequency_penalty": 0, "presence_penalty": 0, **SAMPLING}
    choices = post(client, url, payload, row["id"])
    texts = [c["message"]["content"] for c in choices]
    if len(choices) != k or (k > 1 and len(set(texts)) == 1):
        # n을 지원하지 않거나 같은 답만 돌려주는 Endpoint면 후보마다 seed를 바꿔 한 개씩 뽑는다.
        seeds = [seed(row["id"], str(j)) for j in range(k)]
        choices = []
        for s in seeds:
            choices += post(client, url, dict(payload, n=1, seed=s), row["id"])[:1]
    return {"id": row["id"], "model": model,
            "sampling": {**SAMPLING, "max_tokens": MAX_NEW_TOKENS, "n": k, "seeds": seeds},
            "candidates": [{"text": c["message"]["content"] or "", "finish_reason": c.get("finish_reason")}
                           for c in choices]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3-14b-base")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="앞에서부터 이 개수만 뽑는다(시험 실행)")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--dir", type=Path, default=OUT)
    args = parser.parse_args()
    load_dotenv()
    root, token = os.getenv("HF_ENDPOINT_URL"), os.getenv("HF_TOKEN")
    if not root or not token:
        parser.exit(2, "HF_ENDPOINT_URL and HF_TOKEN are required in the local .env.\n")
    rows = read_rows(args.dir / "inputs.jsonl")[:args.limit]
    out = args.dir / "candidates.jsonl"
    done = {r["id"] for r in read_rows(out)} if out.exists() else set()
    pending = [r for r in rows if r["id"] not in done]
    url = root.rstrip("/") + "/v1/chat/completions"
    started = time.monotonic()
    with httpx.Client(headers={"Authorization": "Bearer " + token}, timeout=180) as client, \
            out.open("a", encoding="utf-8", newline="\n") as f, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(pending), args.workers):
            batch = pending[start:start + args.workers]
            for result in pool.map(lambda r: sample(client, url, args.model, args.k, r), batch):
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()
                done.add(result["id"])
            n = start + len(batch)
            if n % 40 < args.workers or n == len(pending):
                rate = (time.monotonic() - started) / n
                print(f"{len(done)}/{len(rows)} done, {rate:.1f}s per question, "
                      f"~{rate * (len(pending) - n) / 60:.0f} min left", flush=True)
    print(f"Completed {len(done & {r['id'] for r in rows})}/{len(rows)} questions")


if __name__ == "__main__":
    main()
