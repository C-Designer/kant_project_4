"""기본 모델 Endpoint에서 RFT r2 후보 답을 뽑는다. 저장소 루트에서 실행한다.

r1 sample_candidates.py와 같은 샘플링 값(temperature 0.7, top_p 0.8, top_k 20, 최대 512토큰, 비사고 모드)이다.
--round 1은 문항마다 후보 4개를 candidates-1.jsonl에 쓴다. seed는 '42:<문항 ID>'다(r1과 같은 규칙).
--round 2는 1차 후보가 모두 떨어진 문항(build_files.py가 쓴 failed-1.jsonl)만 4개를 더 뽑아 candidates-2.jsonl에 쓴다.
seed는 '42:<문항 ID>:r2'다. 다시 실행하면 이어서 뽑는다. temperature 0.7 생성은 seed만으로 완전히 재현되지 않을 수 있어
후보 파일을 그대로 보관한다.

  python -m research.experiments.yongseok.261206-rft-r2.sample --split train --round 1 --workers 6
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

OUT = Path("outputs/rft-r2")
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
MAX_NEW_TOKENS = 512
RETRY = (409, 429, 502, 503, 504)


def seed(*parts):
    return int.from_bytes(hashlib.sha256(":".join(("42", *parts)).encode("utf-8")).digest()[:4], "big")


def post(client, url, payload, rid):
    retry_until = time.monotonic() + 1200
    while True:
        try:
            response = client.post(url, json=payload)
        except httpx.TransportError:
            if time.monotonic() >= retry_until:
                raise
            time.sleep(30)
            continue
        if response.status_code not in RETRY or time.monotonic() >= retry_until:
            break
        time.sleep(30)
    if response.status_code != 200:
        raise RuntimeError(f"{rid}: HTTP {response.status_code} {response.text[:200]}. Completed rows can be resumed.")
    return response.json()["choices"]


def sample(client, url, model, k, rnd, row):
    """한 요청에 n=k로 뽑는다(r1과 같이). 같은 답만 오거나 개수가 모자라면 후보마다 seed를 바꿔 하나씩 뽑는다."""
    tag = [] if rnd == 1 else [f"r{rnd}"]
    payload = {"model": model, "messages": row["messages"], "chat_template_kwargs": {"enable_thinking": False},
               "max_tokens": MAX_NEW_TOKENS, "n": k, "seed": seed(row["id"], *tag), "repetition_penalty": 1,
               "frequency_penalty": 0, "presence_penalty": 0, **SAMPLING}
    seeds = [payload["seed"]]
    choices = post(client, url, payload, row["id"])
    if len(choices) != k or (k > 1 and len({c["message"]["content"] for c in choices}) == 1):
        seeds = [seed(row["id"], *tag, str(j)) for j in range(k)]
        choices = [post(client, url, dict(payload, n=1, seed=s), row["id"])[0] for s in seeds]
    return {"id": row["id"], "model": model, "round": rnd,
            "sampling": {**SAMPLING, "max_tokens": MAX_NEW_TOKENS, "n": k, "seeds": seeds},
            "candidates": [{"text": c["message"]["content"] or "", "finish_reason": c.get("finish_reason")}
                           for c in choices]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "dev", "pilot"), required=True)
    parser.add_argument("--round", type=int, choices=(1, 2), default=1)
    parser.add_argument("--model", default="qwen3-14b-base")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    load_dotenv(".env")
    root, token = os.getenv("HF_ENDPOINT_URL"), os.getenv("HF_TOKEN")
    if not root or not token:
        parser.exit(2, "HF_ENDPOINT_URL and HF_TOKEN are required in the local .env.\n")
    out_dir = OUT / args.split
    rows = read_rows(out_dir / "inputs.jsonl")
    if args.round == 2:
        failed = {r["id"] for r in read_rows(out_dir / "failed-1.jsonl")}
        rows = [r for r in rows if r["id"] in failed]
    out = out_dir / f"candidates-{args.round}.jsonl"
    done = {r["id"] for r in read_rows(out)} if out.exists() else set()
    pending = [r for r in rows if r["id"] not in done]
    url = root.rstrip("/") + "/v1/chat/completions"
    started = time.monotonic()
    with httpx.Client(headers={"Authorization": "Bearer " + token}, timeout=300) as client, \
            out.open("a", encoding="utf-8", newline="\n") as f, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, result in enumerate(pool.map(lambda r: sample(client, url, args.model, args.k, args.round, r), pending), 1):
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
            if n % 50 == 0 or n == len(pending):
                rate = (time.monotonic() - started) / n
                print(f"{len(done) + n}/{len(rows)} done, {rate:.1f}s per question, "
                      f"~{rate * (len(pending) - n) / 60:.0f} min left", flush=True)
    print(f"Completed round {args.round}: {len(rows)} questions")


if __name__ == "__main__":
    main()
