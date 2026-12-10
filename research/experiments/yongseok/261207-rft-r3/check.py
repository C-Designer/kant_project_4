"""RFT r3: r2 학습 답에 새 검사 두 개를 더 돌리고, 다시 쓸 후보를 뽑는다. 저장소 루트에서 실행한다.

r2 답(outputs/rft-r2/convert/out·fix)에 r3에서 다시 쓴 답(outputs/rft-r3/convert/fix/<split>.jsonl)을 덮어쓴 뒤 검사한다.
새 검사:
  low_coverage      변환 답의 정답(reference) bigram 재현율 < 0.2 (r1 내용에는 정답이 있었는데 말투 변환에서 빠진 것)
  quote_not_in_input  ‘ ’ 안 글자가 지문·제목·질문에 글자 그대로 없음
r2 검사(assemble.problems_of)도 같이 돌린다.

  python -X utf8 research/experiments/yongseok/261207-rft-r3/check.py --split train
출력: outputs/rft-r3/<split>/candidates.jsonl, 화면에 이유별 개수
"""
import argparse
import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path

R2 = Path(__file__).parents[1] / "261206-rft-r2"
sys.path.insert(0, str(R2))
sys.path.insert(0, str(R2.parent / "261204-rft"))
import tone  # noqa: E402
from rft_filter import norm  # noqa: E402

_spec = importlib.util.spec_from_file_location("r2_assemble", R2 / "assemble.py")

R2_OUT = Path("outputs/rft-r2")
R3_OUT = Path("outputs/rft-r3")
QUOTE = re.compile(r"‘([^’]+)’")
MIN_COVERAGE = 0.2


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load(split):
    items, answers = [], {}
    for path in sorted((R2_OUT / "convert" / "batches").glob(f"{split}-*.jsonl")):
        items += read_jsonl(path)
        for sub in ("out", "fix"):
            p = R2_OUT / "convert" / sub / path.name
            if p.exists():
                answers.update({r["id"]: r["answer"] for r in read_jsonl(p)})
    r3_fix = R3_OUT / "convert" / "fix" / f"{split}.jsonl"
    if r3_fix.exists():
        answers.update({r["id"]: r["answer"] for r in read_jsonl(r3_fix)})
    refs = {r["id"]: r["reference"] for r in read_jsonl(R2_OUT / split / "inputs.jsonl")}
    return items, answers, refs


def new_problems(item, answer, reference):
    if item["task"] == "smalltalk" or not answer:
        return []
    found = []
    clean = tone.strip_cites(answer)
    if item["task"] == "convert" and tone.scores(clean, "", reference)["reference_recall"] < MIN_COVERAGE:
        found.append("low_coverage")
    allowed = norm(item["passage"] + item["title"] + item["question"])
    if any(norm(q) not in allowed for q in QUOTE.findall(answer)):
        found.append("quote_not_in_input")
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "dev"), default="train")
    args = parser.parse_args()
    sys.argv = [sys.argv[0]]
    assemble = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(assemble)
    items, answers, refs = load(args.split)
    rows, reasons = [], Counter()
    for item in items:
        answer = answers.get(item["id"])
        found = assemble.problems_of(item, answer) + new_problems(item, answer, refs[item["id"]])
        if found:
            reasons.update(found)
            rows.append({"id": item["id"], "persona": item["persona"], "task": item["task"], "problems": found,
                         "question": item["question"], "reference": refs[item["id"]],
                         "content": item.get("content"), "answer": answer})
    target = R3_OUT / args.split / "candidates.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(json.dumps({"split": args.split, "items": len(items), "flagged": len(rows),
                      "reasons": dict(reasons.most_common()), "file": str(target)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
