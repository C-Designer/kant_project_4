from pathlib import Path

from scripts.check_splits import check, load
from scripts.freeze_splits import DATA, read_rows


def test_documents_and_passages_are_disjoint_and_candidates_are_accounted_for():
    parts = load(Path("data/splits"))
    assert check(parts) == ([], [])
    train = {r["id"] for r in read_rows(DATA / "train_candidates.jsonl")}
    test = {r["id"] for r in read_rows(DATA / "test_candidates.jsonl")}
    ids = {k: {r["question_id"] for r in rows} for k, rows in parts.items()}
    assert ids["train"].isdisjoint(ids["dev"])
    assert ids["train"] | ids["dev"] == train
    assert ids["final"] == test
    sample = read_rows(Path("research/training/first-sft-ids.jsonl"))
    doc = {r["question_id"]: r["doc_id"] for r in parts["train"]}
    assert len({doc[r["id"]] for r in sample}) == len(sample) == 128


def test_published_search_metrics_match_each_development_input():
    folders = Path("research/evaluation/dev")
    scores = read_rows(folders / "bm25-per-query.jsonl")
    dev = read_rows(Path("data/splits/dev.jsonl"))
    gold = {r["id"]: r["context_id"] for r in read_rows(DATA / "train_candidates.jsonl")}
    assert [r["id"] for r in scores] == [r["question_id"] for r in dev]
    for row in scores:
        assert row["hit_at_5"] == (gold[row["id"]] in row["ranked_contexts"])
        assert row["input_hit"] == (gold[row["id"]] in row["packed_contexts"])
        assert len(row["ranked_contexts"]) <= 5
        assert 0 < row["input_tokens"] <= 1792
