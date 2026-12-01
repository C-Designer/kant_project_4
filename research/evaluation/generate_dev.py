"""Generate the development baseline using the course vLLM Endpoint."""
import argparse
import json
import os
import time
from pathlib import Path

import httpx
import yaml
from dotenv import load_dotenv

from research.evaluation.run_dev import OUT
from scripts.freeze_splits import read_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", choices=["gold", "retrieved"], default="gold")
    parser.add_argument("--model", default="qwen3-14b-base")
    args = parser.parse_args()
    load_dotenv()
    root, token = os.getenv("HF_ENDPOINT_URL"), os.getenv("HF_TOKEN")
    if not root or not token:
        parser.exit(2, "HF_ENDPOINT_URL and HF_TOKEN are required in the local environment.\n")
    config = yaml.safe_load(Path("config/generation.yaml").read_text())
    rows = read_rows(OUT / f"{args.inputs}.jsonl")
    if [r["id"] for r in rows] != [r["question_id"] for r in read_rows(Path("data/splits/dev.jsonl"))]:
        raise ValueError("Input manifest does not match the frozen dev split")
    out = OUT / (args.inputs + "-" + args.model.replace("/", "_") + "-answers.jsonl")
    done = {r["id"] for r in read_rows(out)} if out.exists() else set()
    url = root.rstrip("/") + "/v1/chat/completions"
    with httpx.Client(headers={"Authorization": "Bearer " + token}, timeout=120) as client:
        with out.open("a", encoding="utf-8") as answers:
            for r in rows:
                if r["id"] in done:
                    continue
                payload = {
                    "model": args.model, "messages": r["messages"],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "temperature": config["temperature"], "top_p": config["top_p"],
                    "seed": config["seed"], "max_tokens": config["max_new_tokens"],
                    "top_k": -1, "repetition_penalty": 1, "frequency_penalty": 0, "presence_penalty": 0,
                }
                retry_until = time.monotonic() + 300
                while True:
                    response = client.post(url, json=payload)
                    if response.status_code not in (429, 502, 503, 504) or time.monotonic() >= retry_until:
                        break
                    retry = response.headers.get("retry-after", "")
                    time.sleep(min(max(1, int(retry)) if retry.isdigit() else 45, max(0, retry_until - time.monotonic())))
                if response.status_code != 200:
                    raise RuntimeError(f"{r['id']}: HTTP {response.status_code}. Completed rows can be resumed.")
                answer = response.json()["choices"][0]["message"]["content"]
                if not isinstance(answer, str) or not answer.strip():
                    raise RuntimeError(f"{r['id']}: empty answer")
                answers.write(json.dumps({"id": r["id"], "model": args.model, "answer": answer},
                                         ensure_ascii=False) + "\n")
                answers.flush()
                done.add(r["id"])
    print(f"Completed {len(done)}/{len(rows)} development answers")


if __name__ == "__main__":
    main()
