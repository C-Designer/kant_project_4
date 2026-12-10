"""말투 변환 결과를 검사하고 RFT r2 학습 파일(train)과 dev 정답 loss 파일을 만든다. 저장소 루트에서 실행한다.

입력: outputs/rft-r2/convert/batches/<split>-NN.jsonl, outputs/rft-r2/convert/out/<split>-NN.jsonl,
      outputs/rft-r2/<split>/inputs.jsonl (v5 messages)
검사(걸리면 flagged-<split>.jsonl에 적고 파일을 만들지 않는다. --allow-flagged로 넘길 수 있다):
  빠진 답, 존댓말, "~다" 보고서체, 목록, 4문장·220자 초과, 입력에 없는 숫자, 기준서 예시 베끼기,
  전항록: [S1]·질문/지문 단어 섞임, 철민: [S1] 없음·진짜 정답(reference)을 말함,
  같은 두 어절로 시작하는 답이 10% 초과.
출력:
  train: outputs/rft-r2/train/train.jsonl (messages = v5 system, user, assistant)
  dev:   outputs/rft-r2/dev/dev-rft.jsonl (줄마다 id, messages(system·user), answer · 315줄)
  공통:  outputs/rft-r2/<split>/assemble-summary.json

  python -m research.experiments.yongseok.261206-rft-r2.assemble --split train
"""
import argparse
import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "261204-rft"))
from build_train import count_tokens  # noqa: E402

from research.evaluation.community_inputs import sha256, write_jsonl  # noqa: E402
from research.evaluation.run_dev import Inputs  # noqa: E402
from scripts.freeze_splits import read_rows  # noqa: E402

_spec = importlib.util.spec_from_file_location("r2_tone", HERE / "tone.py")
tone = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tone)

CONVERT = Path("outputs/rft-r2/convert")
OUT = Path("outputs/rft-r2")
GUIDE_EXAMPLES = ["할당 안 지키면 보조금 깎임", "포인트는 ‘엄격한’ 이거임. 헌재가 빡빡하게 따졌다는 거지",
                  "선거인단이 뽑는 걸로 바뀌었어. 흐름은 ‘들어가며’부터 읽어봐",
                  "아 ‘기여분’이 더 챙긴 사람 몫을 쳐주는 거구나. 그럼 유언이나 그걸로 뜻을 반영하는 거네",
                  "물은 건 무슨 절차였냐잖아. 정부가 법안 발의해서 국회에 낸 거",
                  "라이플식이라는 말 재밌네ㅋㅋ 관심 법안 몇 개만 골라서 통과에 올인하는 거래",
                  "붕어빵은 꼬리부터 먹는 게 편하지 않냐", "해방 후엔 대통령이 임용했다던데 그게 답 아님?"]
POLITICS = re.compile(r"국회|법안|선거|정당|의원|대통령|정부|법률|투표")
DIGITS = re.compile(r"\d+")
OPENER_SHARE = 0.10
MAX_INPUT_TOKENS, MAX_NEW_TOKENS, MAX_TOKENS = 3584, 512, 4096


def problems_of(item, answer):
    text = (answer or "").strip()
    if not text:
        return ["empty"]
    clean = tone.strip_cites(text)
    sents = tone.sentences(clean) or [clean]
    found = []
    if tone.HONORIFIC_ANY.search(clean) or any(tone.HONORIFIC_END.search(tone.ending(s)) for s in sents):
        found.append("honorific")
    if any(tone.REPORT_END.search(tone.ending(s)) for s in sents):
        found.append("report_style")
    if tone.LIST_LINE.search(text):
        found.append("list_or_bold")
    if len(sents) > 3 or len(clean) > 220:
        found.append("too_long")
    ab = tone.bigrams(clean)
    for ex in GUIDE_EXAMPLES:
        eb = tone.bigrams(ex)
        if ab and len(ab & eb) / min(len(ab), len(eb)) >= 0.6:
            found.append("copies_guide_example")
            break
    task = item["task"]
    if task == "smalltalk":
        source = item["question"]
        overlap = len(ab & tone.bigrams(source)) / len(ab) if ab else 1.0
        if tone.CITE.search(text):
            found.append("joker_cites")
        if overlap > 0.3 or POLITICS.search(clean):
            found.append("joker_on_topic")
        return found
    allowed = item["passage"] + item["title"] + item["question"] + item.get("content", "")
    if set(DIGITS.findall(clean)) - set(DIGITS.findall(allowed)):
        found.append("number_not_in_input")
    if task == "mislead":
        if not tone.CITE.search(text):
            found.append("claim_no_cite")
        if tone.scores(clean, item["passage"], item["forbidden"])["reference_recall"] >= 0.5:
            found.append("claim_gives_answer")
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    parser.add_argument("--allow-flagged", action="store_true")
    args = parser.parse_args()
    split = args.split
    items, answers = [], {}
    for path in sorted((CONVERT / "batches").glob(f"{split}-*.jsonl")):
        items += read_rows(path)
        out = CONVERT / "out" / path.name
        fix = CONVERT / "fix" / path.name
        for p in (out, fix):  # 다시 쓴 답(fix)이 있으면 그걸 쓴다
            if p.exists():
                answers.update({r["id"]: r["answer"] for r in read_rows(p)})
    inputs_rows = {r["id"]: r for r in read_rows(OUT / split / "inputs.jsonl")}
    if len(items) != len(inputs_rows) or {i["id"] for i in items} != set(inputs_rows):
        raise ValueError("Batches do not cover the split inputs")

    flagged, reasons = [], Counter()
    openers = Counter(tone.opener(answers[i["id"]]) for i in items if answers.get(i["id"]))
    cap = int(OPENER_SHARE * len(items))
    over = {o for o, c in openers.items() if c > cap}
    for item in items:
        found = problems_of(item, answers.get(item["id"]))
        if answers.get(item["id"]) and tone.opener(answers[item["id"]]) in over:
            found.append("opener_over_10pct")
        if found:
            reasons.update(found)
            flagged.append({"id": item["id"], "persona": item["persona"], "task": item["task"], "problems": found,
                            "answer": answers.get(item["id"])})
    write_jsonl(OUT / split / "flagged.jsonl", flagged)
    summary = {"split": split, "items": len(items), "answered": sum(1 for i in items if answers.get(i["id"])),
               "flagged": len(flagged), "flag_reasons": dict(reasons.most_common()),
               "top_openers": openers.most_common(8), "opener_cap": cap}
    if flagged and not args.allow_flagged:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"{len(flagged)} flagged answers in {OUT / split / 'flagged.jsonl'}; fix them or pass --allow-flagged")
        return

    inputs = Inputs()
    records = []
    for item in items:
        row = inputs_rows[item["id"]]
        messages = row["train_messages"] + [{"role": "assistant", "content": answers[item["id"]].strip()}]
        input_tokens, answer_tokens = count_tokens(inputs, messages)
        if input_tokens > MAX_INPUT_TOKENS or answer_tokens > MAX_NEW_TOKENS or input_tokens + answer_tokens > MAX_TOKENS:
            raise ValueError(f"{item['id']}: over the length limit ({input_tokens}+{answer_tokens})")
        records.append({"id": item["id"], "persona": item["persona"], "scored": row["scored"], "task": item["task"],
                        "content_source": item.get("content_source"), "input_tokens": input_tokens,
                        "answer_tokens": answer_tokens, "messages": messages})
    if split == "dev":
        target = OUT / "dev" / "dev-rft.jsonl"
        write_jsonl(target, [{"id": r["id"], "messages": r["messages"][:-1], "answer": r["messages"][-1]["content"]}
                             for r in records])
    else:
        target = OUT / "train" / "train.jsonl"
        write_jsonl(target, records)
    summary.update({
        "rows": len(records),
        "by_task": dict(Counter(r["task"] for r in records)),
        "content_source": dict(Counter(r["content_source"] for r in records if r["task"] == "convert")),
        "max_answer_tokens": max(r["answer_tokens"] for r in records),
        "max_input_tokens": max(r["input_tokens"] for r in records),
        "guide_sha256": sha256(HERE / "convert-guide.md"),
        "file": str(target), "sha256": sha256(target),
    })
    (OUT / split / "assemble-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                       encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
