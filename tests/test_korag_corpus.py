import json

import pytest

pymupdf = pytest.importorskip("pymupdf")
pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq

from scripts.korag_corpus import build_corpus


def pdf_bytes(title):
    with pymupdf.open() as doc:
        for n in (1, 2):
            doc.new_page().insert_text((30, 40), f"{title} {n}")
        return doc.tobytes()


def test_duplicate_aliases_ambiguous_names_and_uncited_pages(tmp_path):
    source_dir = tmp_path / "raw" / "sources"
    source_dir.mkdir(parents=True)
    pdf_a, pdf_b = pdf_bytes("A"), pdf_bytes("B")
    pq.write_table(pa.table({
        "category": ["administration"] * 3 + ["education"],
        "name": [" 가.pdf\n", "충돌", "충돌", "제외"], "content": [pdf_a, pdf_a, pdf_b, pdf_bytes("C")],
    }), source_dir / "train-01.parquet")
    pq.write_table(pa.table({
        "category": ["administration"], "name": ["사본"], "content": [pdf_a],
    }), source_dir / "validation-01.parquet")
    (source_dir / "unverified.parquet").write_bytes(b"not part of this release")
    out = tmp_path / "out"
    index = build_corpus(
        tmp_path / "raw", out, {("validation", "사본"): {2}}, 1,
        source_paths=(source_dir / "train-01.parquet", source_dir / "validation-01.parquet"),
    )
    pdf_a_id = index["sources"]["train", "가.pdf"]["doc_id"]
    assert index["sources"]["validation", "사본"]["doc_id"] == pdf_a_id
    assert index["sources"]["train", "충돌"] == {"error": "ambiguous_source"}
    assert set(index["evidence"]) == {(pdf_a_id, 2)}
    assert index["evidence"][pdf_a_id, 2]["text"] == "A 2"
    assert index["counts"]["source_rows"] == 4
    assert index["counts"]["raw_pages_including_duplicate_pdfs"] == 8
    docs = [json.loads(line) for line in (out / "documents.jsonl").read_text().splitlines()]
    pages = [json.loads(line) for line in (out / "pages.jsonl").read_text().splitlines()]
    assert {r["text"] for r in pages} == {"A 1", "A 2", "B 1", "B 2"}
    assert len(docs) == 2
    assert len({row["page_id"] for row in pages}) == 4
