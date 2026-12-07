"""dev 315문항에 r1과 같은 RFT 후보 생성 입력을 만든다. 저장소 루트에서 실행한다.

r1 build_inputs.py와 같은 형식(prompts/qa.yaml, 정답 지문 1개)이고 문항만 dev다. 출력 폴더에서 r1 코드를 그대로 쓴다.

  python -m research.experiments.yongseok.261206-rft-r2.rft_dev_inputs
  python -m research.experiments.yongseok.261204-rft.sample_candidates --dir outputs/rft-r2/content-dev --workers 4
  python -m research.experiments.yongseok.261204-rft.build_train --dir outputs/rft-r2/content-dev
"""
from pathlib import Path

from research.evaluation.community_inputs import write_jsonl
from research.evaluation.questions import evaluation_questions
from research.evaluation.run_dev import Inputs
from scripts.freeze_splits import DATA, read_rows

OUT = Path("outputs/rft-r2/content-dev")
MAX_INPUT_TOKENS = 3584


def main():
    inputs = Inputs()
    corpus = {r["context_id"]: r for r in read_rows(DATA / "corpus.jsonl")}
    rows, dropped = [], []
    for q in evaluation_questions("dev"):
        doc = corpus[q["context_id"]]
        messages = inputs.messages(q["question"], f"[{doc['doc_title']}]\n{doc['context']}")
        tokens = inputs.length(messages)
        if tokens > MAX_INPUT_TOKENS:
            dropped.append({"id": q["id"], "reason": "input_too_long", "input_tokens": tokens})
            continue
        rows.append({"id": q["id"], "doc_id": q["doc_id"], "context_id": q["context_id"], "format": "gold",
                     "question": q["question"], "reference": q["answer_text"], "expect_not_found": False,
                     "input_tokens": tokens, "messages": messages})
    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT / "inputs.jsonl", rows)
    write_jsonl(OUT / "input-dropped.jsonl", dropped)
    print(f"dev inputs {len(rows)}, dropped {len(dropped)}")


if __name__ == "__main__":
    main()
