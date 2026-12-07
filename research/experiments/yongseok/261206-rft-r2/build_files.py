"""후보 답을 검사해 RFT r2 학습 파일(train)과 dev 정답 loss 파일을 만든다. 저장소 루트에서 실행한다.

입력: outputs/rft-r2/<split>/inputs.jsonl, candidates-1.jsonl(+ 있으면 candidates-2.jsonl) (sample.py로 뽑음)
검사: tone.check() = 입력 근거(r1 필터 기준을 구어에 맞춘 것) + 커뮤니티 말투 + 페르소나 행동.
고르기: 통과 후보 중 tone.rank() 1등. 단 같은 두 어절로 시작하는 답이 고른 답의 10%를 넘지 않게 한다.
후보가 모두 떨어지면:
  - 채점 페르소나: 기존 정답 구절(answer_text)을 쓴다 (r1과 같음).
  - 전항록·철민: train에서는 뺀다(dropped.jsonl). dev 파일은 315줄을 채워야 해서 answer_text를 쓴다.
출력 messages는 학습·평가와 같은 prompts/community.yaml v5 입력이다(생성용 지시문이 아님).

  python -m research.experiments.yongseok.261206-rft-r2.build_files --split train
  python -m research.experiments.yongseok.261206-rft-r2.build_files --split dev
출력:
  train: outputs/rft-r2/train/train.jsonl (messages = system, user, assistant)
  dev:   outputs/rft-r2/dev/dev-rft.jsonl (줄마다 id, messages(system·user), answer · 315줄)
  공통:  rejected.jsonl, dropped.jsonl, summary.json
"""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path

import yaml

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "261204-rft"))
from build_train import count_tokens  # noqa: E402

from research.evaluation.community_inputs import sha256, write_jsonl  # noqa: E402
from research.evaluation.run_dev import Inputs  # noqa: E402
from scripts.freeze_splits import read_rows  # noqa: E402

_spec = importlib.util.spec_from_file_location("r2_tone", HERE / "tone.py")
tone = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tone)

OUT = Path("outputs/rft-r2")
UNSCORED = ("dry_joker", "claim_checker")
OPENER_SHARE = 0.10
MAX_INPUT_TOKENS, MAX_NEW_TOKENS, MAX_TOKENS = 3584, 512, 4096


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "dev", "pilot"), required=True)
    args = parser.parse_args()
    out = OUT / args.split
    gen = yaml.safe_load((HERE / "community-gen.yaml").read_text(encoding="utf-8"))
    examples = {p: v["example"].split(" / ") + [d["reply"] for d in gen.get("demos", {}).get(p, [])]
                for p, v in gen["personas"].items()}
    rows = read_rows(out / "inputs.jsonl")
    candidate_files = sorted(out.glob("candidates-*.jsonl"))
    candidates = {}
    for path in candidate_files:
        for c in read_rows(path):
            candidates.setdefault(c["id"], {"id": c["id"], "candidates": []})["candidates"] += c["candidates"]
    missing = [r["id"] for r in rows if r["id"] not in candidates]
    if missing:
        raise ValueError(f"{len(missing)} questions have no candidates, e.g. {missing[:3]}")
    inputs = Inputs()
    cap = max(5, math.floor(OPENER_SHARE * len(rows)))

    chosen, rejected, dropped = {}, [], []
    openers, reasons, per_q_pass, over_cap = Counter(), Counter(), Counter(), 0
    order = sorted(rows, key=lambda r: hashlib.sha256(("rft-r2-order:" + r["id"]).encode()).digest())
    for row in order:
        passed = []
        for j, cand in enumerate(candidates[row["id"]]["candidates"]):
            text = (cand["text"] or "").strip()
            ok, problems, s = tone.check(row, text, cand.get("finish_reason") or "stop", examples[row["persona"]])
            if ok:
                passed.append((tone.rank(s, text), j, text))
            else:
                reasons.update(problems)
                rejected.append({"id": row["id"], "persona": row["persona"], "candidate": j, "problems": problems,
                                 "text": text})
        per_q_pass[len(passed)] += 1
        passed.sort(key=lambda p: (p[0], p[1]))
        pick = next((p for p in passed if openers[tone.opener(p[2])] < cap), passed[0] if passed else None)
        if pick:
            if openers[tone.opener(pick[2])] >= cap:
                over_cap += 1
            openers[tone.opener(pick[2])] += 1
            chosen[row["id"]] = ("candidate", pick[1], pick[2])
        elif row["persona"] in UNSCORED and args.split != "dev":
            dropped.append({"id": row["id"], "reason": "persona_behavior_not_made", "persona": row["persona"]})
        else:
            chosen[row["id"]] = ("reference", None, row["reference"])

    records = []
    for row in rows:  # 출력은 입력(배정표) 순서
        if row["id"] not in chosen:
            continue
        source, j, answer = chosen[row["id"]]
        messages = row["train_messages"] + [{"role": "assistant", "content": answer}]
        input_tokens, answer_tokens = count_tokens(inputs, messages)
        if input_tokens > MAX_INPUT_TOKENS or answer_tokens > MAX_NEW_TOKENS or input_tokens + answer_tokens > MAX_TOKENS:
            if args.split == "dev":
                raise ValueError(f"{row['id']}: dev answer over the length limit ({input_tokens}+{answer_tokens})")
            dropped.append({"id": row["id"], "reason": "too_many_tokens", "input_tokens": input_tokens,
                            "answer_tokens": answer_tokens})
            continue
        records.append({"id": row["id"], "persona": row["persona"], "scored": row["scored"], "answer_source": source,
                        "candidate": j, "input_tokens": input_tokens, "answer_tokens": answer_tokens,
                        "messages": messages})

    if args.split == "dev":
        target = out / "dev-rft.jsonl"
        write_jsonl(target, [{"id": r["id"], "messages": r["messages"][:-1], "answer": r["messages"][-1]["content"]}
                             for r in records])
    else:
        target = out / "train.jsonl"
        write_jsonl(target, records)
    write_jsonl(out / "rejected.jsonl", rejected)
    no_pass = [r["id"] for r in rows if r["id"] not in chosen or chosen[r["id"]][0] != "candidate"]
    write_jsonl(out / f"failed-{len(candidate_files)}.jsonl", [{"id": i} for i in no_pass])
    write_jsonl(out / "dropped.jsonl", dropped)

    by_persona = {}
    for p in gen["personas"]:
        rs = [r for r in records if r["persona"] == p]
        by_persona[p] = {"candidate": sum(r["answer_source"] == "candidate" for r in rs),
                         "reference": sum(r["answer_source"] == "reference" for r in rs),
                         "dropped": sum(d.get("persona") == p for d in dropped)}
    from_candidates = [r for r in records if r["answer_source"] == "candidate"]
    summary = {
        "split": args.split, "inputs": len(rows), "rows": len(records),
        "from_candidates": len(from_candidates),
        "from_reference": len(records) - len(from_candidates),
        "dropped": len(dropped), "dropped_by_reason": dict(Counter(d["reason"] for d in dropped)),
        "by_persona": by_persona,
        "passing_candidates_per_question": dict(sorted(per_q_pass.items())),
        "reject_reasons": dict(reasons.most_common()),
        "opener_cap": cap, "picked_over_opener_cap": over_cap,
        "top_openers": openers.most_common(10),
        "max_answer_tokens": max(r["answer_tokens"] for r in records),
        "max_input_tokens": max(r["input_tokens"] for r in records),
        "gen_prompt_sha256": sha256(HERE / "community-gen.yaml"),
        "candidate_rounds": len(candidate_files),
        "candidates_sha256": {p.name: sha256(p) for p in candidate_files},
        "file": str(target), "sha256": sha256(target),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
