"""후보 답을 검사해 학습 데이터를 만든다. 저장소 루트에서 실행한다.

입력: outputs/rft/inputs.jsonl, outputs/rft/input-dropped.jsonl, outputs/rft/candidates.jsonl
출력(outputs/rft/):
  train.jsonl          학습용. messages = system, user, assistant(통과한 후보 중 rank() 1등).
                       후보가 모두 떨어진 문항은 기존 정답 구절을 쓴다. answer_source = candidate / reference
  rejected.jsonl       떨어진 후보와 이유 (필터 점검용)
  dropped.jsonl        '만들 수 없는 문항'과 이유. 길이 한도를 넘은 문항
  dpo-candidates.jsonl 같은 문항의 (통과 답, 떨어진 답) 쌍. DPO 선호쌍 후보로 쓸 수 있다
  review-sample.csv    사람이 확인할 표본 50개. 후보로 만든 문항에서만 뽑는다 (엑셀·구글시트에서 열기)
  train-summary.json   개수, 탈락 이유, train.jsonl·candidates.jsonl sha256

길이는 공통 스펙 1-5를 따른다: 입력 ≤ 3,584, 답 ≤ 512, 합계 ≤ 4,096토큰. 넘치면 자르지 않고 뺀다.
"""
import argparse
import csv
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rft_filter import check, rank  # noqa: E402

from research.evaluation.community_inputs import sha256, write_jsonl  # noqa: E402
from research.evaluation.run_dev import Inputs  # noqa: E402
from scripts.freeze_splits import read_rows  # noqa: E402

OUT = Path("outputs/rft")
MAX_INPUT_TOKENS, MAX_NEW_TOKENS, MAX_TOKENS = 3584, 512, 4096


def count_tokens(inputs, messages):
    """(입력 토큰, 답 토큰)을 센다. 학습 스크립트와 같이 생성 프롬프트까지를 입력으로 본다."""
    render = inputs.chat.render
    prefix = render(messages=messages[:-1], add_generation_prompt=True, enable_thinking=False)
    full = render(messages=messages, add_generation_prompt=False, enable_thinking=False)
    pre = inputs.tokenizer.encode(prefix, add_special_tokens=False).ids
    ids = inputs.tokenizer.encode(full, add_special_tokens=False).ids
    if ids[:len(pre)] != pre:
        raise ValueError("Chat template prefix does not match the training text")
    return len(pre), len(ids) - len(pre)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=OUT)
    out = parser.parse_args().dir
    inputs = Inputs()
    rows = {r["id"]: r for r in read_rows(out / "inputs.jsonl")}
    candidates = read_rows(out / "candidates.jsonl")
    train, rejected, pairs = [], [], []
    dropped = read_rows(out / "input-dropped.jsonl") if (out / "input-dropped.jsonl").exists() else []
    reasons_count, per_question_pass = Counter(), Counter()
    for c in candidates:
        row = rows[c["id"]]
        source = row["messages"][1]["content"]   # 실제로 보낸 지문과 질문
        passed, bad = [], []
        for j, cand in enumerate(c["candidates"]):
            ok, reasons, s = check(cand["text"], source, row["reference"], row["expect_not_found"],
                                   cand.get("finish_reason") or "stop")
            if ok:
                passed.append((rank(s), j, cand["text"], s))
            else:
                reasons_count.update(reasons)
                bad.append({"id": c["id"], "candidate": j, "reasons": reasons, "text": cand["text"], **s})
        rejected += bad
        per_question_pass[len(passed)] += 1
        if passed:
            passed.sort(key=lambda p: (p[0], p[1]))
            _, j, answer, _ = passed[0]
            answer_source = "candidate"
        else:  # 후보가 모두 떨어지면 기존 정답 구절로 학습한다
            j, answer, answer_source = None, row["reference"], "reference"
        messages = row["messages"] + [{"role": "assistant", "content": answer}]
        input_tokens, answer_tokens = count_tokens(inputs, messages)
        if input_tokens > MAX_INPUT_TOKENS or answer_tokens > MAX_NEW_TOKENS \
                or input_tokens + answer_tokens > MAX_TOKENS:
            dropped.append({"id": c["id"], "reason": "too_many_tokens",
                            "input_tokens": input_tokens, "answer_tokens": answer_tokens})
            continue
        train.append({"id": c["id"], "doc_id": row["doc_id"], "format": row["format"],
                      "expect_not_found": row["expect_not_found"], "answer_source": answer_source, "candidate": j,
                      "input_tokens": input_tokens, "answer_tokens": answer_tokens, "messages": messages})
        if answer_source == "candidate":
            for r in bad:
                pairs.append({"id": c["id"], "prompt": row["messages"], "chosen": answer, "rejected": r["text"],
                              "rejected_reasons": r["reasons"]})

    from_candidates = [t for t in train if t["answer_source"] == "candidate"]
    order = sorted(from_candidates, key=lambda t: hashlib.sha256(("rft-v1-review:" + t["id"]).encode()).digest())
    with (out / "review-sample.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "format", "question", "reference", "answer", "정확성(O/X)", "입력 근거(O/X)", "메모"])
        for t in order[:50]:
            row = rows[t["id"]]
            w.writerow([t["id"], t["format"], row["question"], row["reference"], t["messages"][-1]["content"], "", "", ""])

    write_jsonl(out / "train.jsonl", train)
    write_jsonl(out / "rejected.jsonl", rejected)
    write_jsonl(out / "dropped.jsonl", dropped)
    write_jsonl(out / "dpo-candidates.jsonl", pairs)
    lengths = [len(t["messages"][-1]["content"]) for t in from_candidates]
    summary = {
        "inputs": len(rows), "questions_with_candidates": len(candidates),
        "missing_candidates": len(rows) - len({c["id"] for c in candidates}),
        "train": len(train),
        "train_from_candidates": len(from_candidates),
        "train_from_reference": len(train) - len(from_candidates),  # 후보가 모두 떨어져 기존 정답을 쓴 문항
        "dropped": len(dropped),
        "dropped_by_reason": dict(Counter(d["reason"] for d in dropped)),
        "passing_candidates_per_question": dict(sorted(per_question_pass.items())),
        "reject_reasons": dict(reasons_count.most_common()),
        "candidate_answer_chars_median": statistics.median(lengths) if lengths else None,
        "max_input_tokens": max((t["input_tokens"] for t in train), default=None),
        "max_answer_tokens": max((t["answer_tokens"] for t in train), default=None),
        "dpo_candidate_pairs": len(pairs),
        "candidates_sha256": sha256(out / "candidates.jsonl"),
        "train_sha256": sha256(out / "train.jsonl"),
    }
    (out / "train-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
