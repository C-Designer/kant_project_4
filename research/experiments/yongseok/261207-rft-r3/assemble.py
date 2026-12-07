"""RFT r3 학습 파일을 만든다. 저장소 루트에서 실행한다.

r2와 같은 입력(outputs/rft-r2/train/inputs.jsonl, v5 messages)에 r2 답을 쓰고, r3에서 다시 쓴 답(정답 요소·인용 28행, 전항록 207행 전부)
(outputs/rft-r3/convert/fix/train.jsonl)으로 바꿔 끼운다. 철민 행은 2번 넣는다. 검사는 r2 검사 + check.py의 인용 검사.
low_coverage는 사람이 읽고 남긴 행(말만 바꾼 정상 답)이 있어서 막지 않고 개수만 적는다.

  PYTHONPATH=. python -X utf8 research/experiments/yongseok/261207-rft-r3/assemble.py
출력: outputs/rft-r3/train/train.jsonl, outputs/rft-r3/train/assemble-summary.json
"""
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
_check_spec = importlib.util.spec_from_file_location("r3_check", HERE / "check.py")
check = importlib.util.module_from_spec(_check_spec)
_check_spec.loader.exec_module(check)

sys.path.insert(0, str(HERE.parent / "261204-rft"))
from build_train import count_tokens  # noqa: E402

from research.evaluation.community_inputs import sha256, write_jsonl  # noqa: E402
from research.evaluation.run_dev import Inputs  # noqa: E402

MAX_INPUT_TOKENS, MAX_NEW_TOKENS, MAX_TOKENS = 3584, 512, 4096
MISLEAD_COPIES = 2


def main():
    sys.argv = [sys.argv[0]]
    assemble = importlib.util.module_from_spec(check._spec)
    check._spec.loader.exec_module(assemble)
    items, answers, refs = check.load("train")
    fixed = {r["id"] for r in check.read_jsonl(check.R3_OUT / "convert" / "fix" / "train.jsonl")}
    inputs_rows = {r["id"]: r for r in check.read_jsonl(check.R2_OUT / "train" / "inputs.jsonl")}
    if {i["id"] for i in items} != set(inputs_rows):
        raise ValueError("Batches do not cover the train inputs")

    blocking, kept = Counter(), Counter()
    for item in items:
        found = assemble.problems_of(item, answers.get(item["id"]))
        found += check.new_problems(item, answers.get(item["id"]), refs[item["id"]])
        for p in found:
            (kept if p == "low_coverage" else blocking)[p] += 1
    if blocking:
        raise SystemExit(f"Blocking problems: {dict(blocking)} (run check.py)")

    inputs = Inputs()
    records = []
    for item in items:
        row = inputs_rows[item["id"]]
        messages = row["train_messages"] + [{"role": "assistant", "content": answers[item["id"]].strip()}]
        input_tokens, answer_tokens = count_tokens(inputs, messages)
        if input_tokens > MAX_INPUT_TOKENS or answer_tokens > MAX_NEW_TOKENS or input_tokens + answer_tokens > MAX_TOKENS:
            raise ValueError(f"{item['id']}: over the length limit ({input_tokens}+{answer_tokens})")
        records.append({"id": item["id"], "persona": item["persona"], "scored": row["scored"], "task": item["task"],
                        "content_source": item.get("content_source"), "r3_fixed": item["id"] in fixed,
                        "input_tokens": input_tokens, "answer_tokens": answer_tokens, "messages": messages})
    jokes = [answers[i["id"]].strip() for i in items if i["task"] == "smalltalk"]
    if len(set(jokes)) != len(jokes):
        raise SystemExit("dry_joker answers must all differ")
    # 철민(mislead) 행은 MISLEAD_COPIES번 넣는다. 복사본 ID는 "train:123#2".
    records += [dict(r, id=f"{r['id']}#{k}") for k in range(2, MISLEAD_COPIES + 1)
                for r in records if r["task"] == "mislead"]
    target = check.R3_OUT / "train" / "train.jsonl"
    write_jsonl(target, records)
    summary = {
        "rows": len(records), "mislead_copies": MISLEAD_COPIES,
        "r3_fixed": len(fixed), "kept_low_coverage_after_review": kept["low_coverage"],
        "dry_joker_distinct": len(set(jokes)),
        "by_task": dict(Counter(r["task"] for r in records)),
        "max_answer_tokens": max(r["answer_tokens"] for r in records),
        "max_input_tokens": max(r["input_tokens"] for r in records),
        "file": str(target), "sha256": sha256(target),
    }
    (check.R3_OUT / "train" / "assemble-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                                  encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
