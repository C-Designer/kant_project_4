"""dev 315문항의 기본 모델 답에 필터를 돌려 팀 확정 판정과 비교한다. 저장소 루트에서 실행한다.

후보 답은 기본 모델에서 뽑으므로 기본 모델 답으로 맞춘다. 학습 데이터에서 중요한 건
"필터가 통과시킨 답이 실제로 두 기준을 통과했는가"(정밀도)다.
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rft_filter import check  # noqa: E402

from scripts.freeze_splits import DATA, read_rows  # noqa: E402

DEV = Path("research/evaluation/dev")


def main():
    corpus = {r["context_id"]: r for r in read_rows(DATA / "corpus.jsonl")}
    labels = {r["id"]: r for r in read_rows(DEV / "team02-sft-review.jsonl")}
    table, reasons_by_label, rows = Counter(), {"good": Counter(), "bad": Counter()}, []
    for b in read_rows(DEV / "base-gold.jsonl"):
        doc = corpus[b["context_id"]]
        source = f"[{doc['doc_title']}]\n{doc['context']}\n{b['question']}"
        lab = labels[b["id"]]
        good = lab["base_accuracy"] == "O" and lab["base_grounding"] == "O"
        passed, reasons, s = check(b["answer"], source, b["reference"])
        table[(passed, good)] += 1
        for r in reasons:
            reasons_by_label["good" if good else "bad"][r] += 1
        rows.append({"id": b["id"], "passed": passed, "good": good, "accuracy": lab["base_accuracy"],
                     "grounding": lab["base_grounding"], "reasons": reasons, **s, "answer": b["answer"]})
    tp, fp, fn, tn = table[(True, True)], table[(True, False)], table[(False, True)], table[(False, False)]
    report = {
        "answers": len(rows), "labelled_good": tp + fn, "labelled_bad": fp + tn,
        "filter_passed": tp + fp, "passed_and_good": tp,
        "precision": round(tp / (tp + fp), 3), "recall": round(tp / (tp + fn), 3),
        "bad_rejected": f"{tn}/{fp + tn}",
        "reasons_on_good": dict(reasons_by_label["good"].most_common()),
        "reasons_on_bad": dict(reasons_by_label["bad"].most_common()),
    }
    out = Path("outputs/rft")
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration-rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (out / "calibration.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
