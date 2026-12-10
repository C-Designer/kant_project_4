"""RFT 후보 생성용 입력을 만든다. 저장소 루트에서 실행한다.

- 문항은 세 명이 같이 쓰는 공용 1,658문항(research/training/shared-sft-ids.jsonl)이다.
- 입력은 정답 지문 1개뿐이고 지시문은 prompts/qa.yaml이다. 학습 데이터에는 community.yaml을 쓰지 않는다.
- 입력은 자르지 않는다. 3,584토큰을 넘는 문항은 input-dropped.jsonl에 '만들 수 없는 문항'으로 적는다.
"""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

from research.evaluation.community_inputs import write_jsonl
from research.evaluation.run_dev import Inputs
from scripts.freeze_splits import DATA, read_rows

OUT = Path("outputs/rft")
SHARED_IDS = Path("research/training/shared-sft-ids.jsonl")
MAX_INPUT_TOKENS = 3584


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", type=Path, default=SHARED_IDS, help="train ID 목록(jsonl)")
    args = parser.parse_args()
    inputs = Inputs()
    allowed = {r["question_id"] for r in read_rows(Path("data/splits/train.jsonl"))}
    questions = {q["id"]: q for q in read_rows(DATA / "train_candidates.jsonl")}
    corpus = {r["context_id"]: r for r in read_rows(DATA / "corpus.jsonl")}
    ids = [r.get("id") or r["question_id"] for r in read_rows(args.ids)]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate IDs in --ids")
    outside = [i for i in ids if i not in allowed]
    if outside:
        raise ValueError(f"IDs outside the train split: {outside[:5]}")

    rows, dropped = [], []
    for qid in sorted(ids, key=lambda i: hashlib.sha256(("rft-v1-order:" + i).encode()).digest()):
        q = questions[qid]
        doc = corpus[q["context_id"]]
        messages = inputs.messages(q["question"], f"[{doc['doc_title']}]\n{doc['context']}")
        tokens = inputs.length(messages)
        if tokens > MAX_INPUT_TOKENS:
            dropped.append({"id": qid, "reason": "input_too_long", "input_tokens": tokens})
            continue
        if q["answer_text"] not in messages[1]["content"]:
            raise ValueError(f"Reference missing from gold input: {qid}")
        rows.append({"id": qid, "doc_id": q["doc_id"], "context_id": q["context_id"], "format": "gold",
                     "question": q["question"], "reference": q["answer_text"], "expect_not_found": False,
                     "input_tokens": tokens, "messages": messages})
    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT / "inputs.jsonl", rows)
    write_jsonl(OUT / "input-dropped.jsonl", dropped)
    summary = {
        "source": str(args.ids), "ids": len(ids), "questions": len(rows), "input_dropped": len(dropped),
        "docs": len({r["doc_id"] for r in rows}), "contexts": len({r["context_id"] for r in rows}),
        "unique_context_answer": len({(r["context_id"], r["reference"]) for r in rows}),
        "mean_input_tokens": round(statistics.mean(r["input_tokens"] for r in rows), 1),
        "max_input_tokens": max(r["input_tokens"] for r in rows),
    }
    (OUT / "inputs-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
