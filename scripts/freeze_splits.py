"""Reproduce the finance-legal-mrc v1 split from the repository root."""
import hashlib
import json
from pathlib import Path

from scripts.check_splits import check
from scripts.select_final import select_final

DATA = Path("data/datasets/finance-legal-mrc")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    train = read_rows(DATA / "train_candidates.jsonl")
    test = read_rows(DATA / "test_candidates.jsonl")
    corpus = {r["context_id"]: r for r in read_rows(DATA / "corpus.jsonl")}
    docs = {r["doc_id"] for r in train}
    ordered = sorted(docs, key=lambda d: hashlib.sha256(("dead-community-v1:" + d).encode()).digest())
    dev = set(ordered[:20])
    splits = {"train": [], "dev": [], "final": []}
    for name, rows in (("train", train), ("final", test)):
        for row in rows:
            context = corpus[row["context_id"]]
            split = "dev" if name == "train" and row["doc_id"] in dev else name
            splits[split].append({"question_id": row["id"], "doc_id": row["doc_id"],
                                  "context_sha256": context["context_sha256"]})
    errors, warnings = check(splits)
    if errors or warnings:
        raise ValueError(errors + warnings)
    pool = splits["final"]
    splits["final_candidates"] = pool
    splits["final"] = select_final(pool, {r["id"]: r["topics"] for r in test})
    for name, rows in splits.items():
        path = Path("data/splits") / f"{name}.jsonl"
        content = "".join(json.dumps(r) + "\n" for r in rows)
        if path.exists() and path.read_text() != content:
            raise ValueError(f"Existing split differs: {path}")
    for name, rows in splits.items():
        path = Path("data/splits") / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
