import hashlib

import pytest

pymupdf = pytest.importorskip("pymupdf")
pytest.importorskip("pyarrow")
tokenizers = pytest.importorskip("tokenizers")

from scripts import korag_ocr
from scripts.download_korag_admin import checksum
from scripts.korag_corpus import source_lookup
from scripts.prepare_korag_variants import METHODS, assemble, compare, extract_parallel, jsonl, save_json, write_jsonl


def test_parallel_extraction_joins_page_results_and_rebuilds_each_qa_context(tmp_path):
    with pymupdf.open() as pdf:
        grid = pdf.new_page(width=260, height=140)
        for x in (15, 110, 200):
            grid.draw_line((x, 15), (x, 85))
        for y in (15, 50, 85):
            grid.draw_line((15, y), (200, y))
        for xy, value in (((20, 38), "Year"), ((115, 38), "Budget"), ((20, 73), "2024"), ((115, 73), "321")):
            grid.insert_text(xy, value, fontsize=10)
        pdf.new_page()  # 텍스트층이 없는 쪽. OCR 엔진의 판정 이후 경로를 검사한다.
        data = pdf.tobytes()
    digest = hashlib.sha256(data).hexdigest()
    (tmp_path / f"{digest}.pdf").write_bytes(data)
    name = "budget.pdf"
    doc = {
        "doc_id": name, "pdf_sha256": digest, "page_count": 2,
        "origins": [{"split": "train", "name": name, "raw_name": name, "shard": "train.parquet", "row": 0}],
    }
    qa = [
        {
            "question_id": f"train:{page}", "upstream_split": "train", "id": str(page),
            "upstream_shard": "qa/train-0.parquet", "upstream_row": page - 1, "source": name,
            "pages": [page], "question": {"content": question, "type": "정보 추출", "noised_questions": []},
            "answer": answer,
        }
        for page, question, answer in ((1, "What is the budget?", "321"), (2, "Which phrase?", "recovered"))
    ]
    cache = tmp_path / "cache"
    entry = cache / korag_ocr.CACHE_VERSION
    entry.mkdir(parents=True)
    ocr = korag_ocr.evaluate_ocr("", "empty", {"lines": [
        {"text": "recovered", "confidence": 1.0, "bbox": [0.1, 0.2, 0.3, 0.4]},
    ]})
    write_jsonl(entry / "records.jsonl", [{"page_id": f"{digest}:p2", **ocr}])
    manifest = {
        "signature": korag_ocr._cache_signature(), "selected_pages": 1, "accepted_pages": 1, "scanned_pages": 2,
        "records_sha256": checksum(entry / "records.jsonl"),
    }
    save_json(entry / "manifest.json", manifest)
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.save(str(tmp_path / "tokenizer.json"))

    extract_parallel(tmp_path, [doc], cache, workers=2)
    out = tmp_path / "output"
    out.mkdir()
    reports = {
        method: assemble(method, tmp_path, out / method, [doc], source_lookup([doc]), {name: {1, 2}}, qa, tmp_path, manifest)
        for method in METHODS
    }
    summary = compare(out, reports)
    assert set(summary["methods"]) == set(METHODS)
    assert summary["common_candidates"]["train"] == ["train:1"]
    assert summary["methods"]["D"]["pages_with_different_text_from_A"] == 1
    for method in METHODS:
        pages = list(jsonl(out / method / "pages.jsonl"))
        assert [p["page_id"] for p in pages] == [f"{digest}:p1", f"{digest}:p2"]
        candidates = list(jsonl(out / method / "train_candidates.jsonl"))
        assert [r["context"] for r in candidates] == [pages[r["pages"][0] - 1]["text"] for r in candidates]
        expected = ["train:2"] if method in "DE" else []
        assert summary["methods"][method]["qa"]["train"]["added_vs_A"] == expected
    assert reports["C"]["corpus"]["validated_tables"] == 1
    assert reports["E"]["page_routes"] == {"B+C": 1, "D": 1}
    assert reports["D"]["ocr_selection"] == {"attempted": 1, "accepted": 1}
