from scripts.check_splits import check


def row(qid, doc, ctx="c"):
    return {"question_id": qid, "doc_id": doc, "context_sha256": ctx}


def test_clean_splits_pass():
    rows = {"train": [row("q1", "a", "h1")], "dev": [row("q2", "b", "h2")], "final": [row("q3", "c", "h3")]}
    assert check(rows) == ([], [])


def test_same_document_in_two_splits_is_error():
    rows = {"train": [row("q1", "a", "h1")], "final": [row("q2", "a", "h2")]}
    errors, _ = check(rows)
    assert len(errors) == 1 and "train∩final" in errors[0]


def test_same_context_under_other_doc_id_is_warning():
    rows = {"train": [row("q1", "a", "same")], "final": [row("q2", "b", "same")]}
    errors, warnings = check(rows)
    assert errors == [] and len(warnings) == 1


def test_duplicate_question_id_is_error():
    rows = {"train": [row("q1", "a"), row("q1", "a")]}
    errors, _ = check(rows)
    assert len(errors) == 1
