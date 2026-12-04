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
    from research.evaluation.questions import evaluation_questions
    from scripts.select_final import select_final

    pool = read_rows(Path("data/splits/final_candidates.jsonl"))
    assert len(pool) == len(test) == 498
    assert {r["question_id"] for r in pool} == test
    assert train.isdisjoint(test)
    assert check({**parts, "final": pool}) == ([], [])
    assert [len(parts[k]) for k in ("train", "dev", "final")] == [5517, 315, 100]
    topics = {r["id"]: r["topics"] for r in read_rows(DATA / "test_candidates.jsonl")}
    assert select_final(list(reversed(pool)), topics) == parts["final"]
    assert len({r["doc_id"] for r in parts["final"]}) == 67
    assert set.union(*(set(topics[q]) for q in ids["final"])) == {"국회", "입법", "선거", "정당"}
    assert [q["id"] for q in evaluation_questions("final")] == [r["question_id"] for r in parts["final"]]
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
