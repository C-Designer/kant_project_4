from pathlib import Path

from scripts.freeze_splits import DATA, read_rows


def evaluation_questions(split):
    source = {"dev": "train_candidates", "final": "test_candidates"}[split]
    candidates = {q["id"]: q for q in read_rows(DATA / f"{source}.jsonl")}
    return [candidates[r["question_id"]] for r in read_rows(Path(f"data/splits/{split}.jsonl"))]
