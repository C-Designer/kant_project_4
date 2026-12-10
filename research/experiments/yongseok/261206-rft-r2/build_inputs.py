"""RFT r2 입력을 만든다. 저장소 루트에서 실행한다.

- 문항: train은 공용 1,658문항(research/training/community-personas.jsonl), dev는 315문항(research/evaluation/dev/community-personas.jsonl).
  페르소나는 두 배정표를 그대로 따른다.
- 입력은 정답 지문 1개다. 학습·loss용 train_messages는 prompts/community.yaml v5로 community_inputs.messages()에서 조립한다
  (평가 시험지와 같은 입력). 후보 생성용 messages는 community-gen.yaml의 일(rewrite·smalltalk·mislead)로 따로 만든다.
- 입력은 자르지 않는다. v5 입력이 3,584토큰을 넘는 문항은 input-dropped.jsonl에 '만들 수 없는 문항'으로 적는다.

  python -m research.experiments.yongseok.261206-rft-r2.build_inputs
"""
import hashlib
import json
import statistics
from pathlib import Path

import yaml

from research.evaluation import community_inputs
from research.evaluation.community_inputs import sha256, write_jsonl
from research.evaluation.questions import evaluation_questions
from research.evaluation.run_dev import Inputs
from scripts.freeze_splits import DATA, read_rows

HERE = Path(__file__).parent
GEN_PROMPT = HERE / "community-gen.yaml"
OUT = Path("outputs/rft-r2")
ASSIGNMENTS = {"train": Path("research/training/community-personas.jsonl"),
               "dev": community_inputs.ASSIGNMENTS["dev"]}


def questions_for(split):
    if split == "dev":
        return {q["id"]: q for q in evaluation_questions("dev")}
    allowed = {r["question_id"] for r in read_rows(Path("data/splits/train.jsonl"))}
    return {q["id"]: q for q in read_rows(DATA / "train_candidates.jsonl") if q["id"] in allowed}


TASKS = {"dry_joker": "smalltalk", "claim_checker": "mislead"}  # 나머지 6종은 rewrite


def gen_messages(gen, persona, question, title, context, reference, qid):
    task = TASKS.get(persona, "rewrite")
    p = gen["personas"][persona]
    system = gen["tasks"][task]
    if task == "rewrite":
        system += "페르소나 지침: " + p["instruction"] + "\n"
    system += "말투 예시(현재 대화와 무관): " + p["example"]
    if task == "smalltalk":
        topics = gen["smalltalk_topics"]
        pick = int.from_bytes(hashlib.sha256(("rft-r2-topic:" + qid).encode()).digest()[:4], "big") % len(topics)
        user = "주제: " + topics[pick]
        return task, [{"role": "system", "content": system}, {"role": "user", "content": user}]
    key = "answer" if task == "rewrite" else "forbidden_answer"

    def turn(q, t, text, ref):
        return json.dumps({"question": q, "evidence": [{"id": "S1", "title": t, "text": text}], key: ref},
                          ensure_ascii=False)

    messages = [{"role": "system", "content": system}]
    for d in gen["demos"][persona]:  # 시범 문답을 앞 대화로 넣는다
        messages += [{"role": "user", "content": turn(d["question"], d["title"], d["snippet"], d["answer"])},
                     {"role": "assistant", "content": d["reply"]}]
    messages.append({"role": "user", "content": turn(question, title, context, reference)})
    return task, messages


def build(split, v5, gen, corpus, inputs):
    questions = questions_for(split)
    assignment = read_rows(ASSIGNMENTS[split])
    rows, dropped = [], []
    for a in assignment:
        q = questions[a["question_id"]]
        doc = corpus[q["context_id"]]
        passages = [(doc["doc_title"], doc["context"])]
        train_messages = community_inputs.messages(v5, a["persona"], q["question"], passages)
        tokens = inputs.length(train_messages)
        if tokens > community_inputs.MAX_INPUT_TOKENS:
            dropped.append({"id": q["id"], "reason": "input_too_long", "input_tokens": tokens})
            continue
        task, messages = gen_messages(gen, a["persona"], q["question"], doc["doc_title"], doc["context"],
                                      q["answer_text"], q["id"])
        rows.append({"id": q["id"], "split": split, "persona": a["persona"], "scored": a["scored"], "task": task,
                     "doc_id": q["doc_id"], "question": q["question"], "reference": q["answer_text"],
                     "title": doc["doc_title"], "context": doc["context"], "input_tokens": tokens,
                     "messages": messages,
                     "train_messages": train_messages})
    out = OUT / split
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "inputs.jsonl", rows)
    write_jsonl(out / "input-dropped.jsonl", dropped)
    return {"split": split, "assignment": str(ASSIGNMENTS[split]), "assignment_sha256": sha256(ASSIGNMENTS[split]),
            "questions": len(rows), "input_dropped": len(dropped),
            "mean_input_tokens": round(statistics.mean(r["input_tokens"] for r in rows), 1),
            "max_input_tokens": max(r["input_tokens"] for r in rows)}


def main():
    v5 = community_inputs.load_prompt()
    gen = yaml.safe_load(GEN_PROMPT.read_text(encoding="utf-8"))
    if list(gen["personas"]) != list(v5["personas"]):
        raise ValueError("community-gen.yaml personas must match v5 personas")
    corpus = {r["context_id"]: r for r in read_rows(DATA / "corpus.jsonl")}
    inputs = Inputs()
    summary = {"prompt_sha256": community_inputs.PROMPT_SHA256, "gen_prompt_sha256": sha256(GEN_PROMPT),
               "splits": [build(s, v5, gen, corpus, inputs) for s in ("train", "dev")]}
    (OUT / "inputs-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
