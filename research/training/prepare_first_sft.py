"""Select up to one example per training document for the first 128-example run."""
import hashlib
from pathlib import Path

from research.evaluation.run_dev import Inputs, write_rows
from scripts.freeze_splits import DATA, read_rows


def main():
    inputs = Inputs()
    allowed = {r["question_id"] for r in read_rows(Path("data/splits/train.jsonl"))}
    docs = {r["context_id"]: r for r in read_rows(DATA / "corpus.jsonl")}
    candidates = [r for r in read_rows(DATA / "train_candidates.jsonl") if r["id"] in allowed]
    candidates.sort(key=lambda r: hashlib.sha256(("first-sft-v1:" + r["id"]).encode()).digest())
    selected, seen = [], set()
    for q in candidates:
        doc = docs[q["context_id"]]
        if doc["doc_id"] in seen or q["answer_text"] not in doc["context"]:
            continue
        messages = inputs.messages(q["question"], f"[{doc['doc_title']}]\n{doc['context']}")
        if inputs.length(messages) > inputs.cap:
            continue
        messages.append({"role": "assistant", "content": q["answer_text"]})
        text = inputs.chat.render(messages=messages, add_generation_prompt=False, enable_thinking=False)
        if len(inputs.tokenizer.encode(text, add_special_tokens=False).ids) > 2048:
            continue
        selected.append({"id": q["id"], "doc_id": doc["doc_id"], "messages": messages})
        seen.add(doc["doc_id"])
        if len(selected) == 128:
            break
    if len(selected) != 128:
        raise ValueError("Not enough eligible training documents")
    out = Path("outputs/first-sft")
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "train.jsonl", selected)
    write_rows(Path("research/training/first-sft-ids.jsonl"), [{"id": q["id"]} for q in selected])


if __name__ == "__main__":
    main()
