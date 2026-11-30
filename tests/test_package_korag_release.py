from hashlib import sha256
import json
from zipfile import ZipFile

from scripts.package_korag_release import METHODS, REVISION, build, encode_jsonl


def test_public_archives_use_common_reviewed_pages_and_reference_only_qa(tmp_path):
    docs = [
        {"doc_id": name, "pdf_sha256": digest * 64, "page_count": count}
        for name, digest, count in [("open.pdf", "a", 3), ("held.pdf", "b", 1)]
    ]
    review = [
        {**docs[0], "status": "allow", "kogl_type": 2, "publisher": "발행처", "author": "발행처",
         "year": 2024, "source_url": "https://example.go.kr/ref", "evidence": "PDF 1쪽 제2유형", "excluded_pages": [3]},
        {**docs[1], "status": "hold"},
    ]
    path = tmp_path / "review.jsonl"
    path.write_bytes(encode_jsonl(review))
    root = tmp_path / "methods"
    for method in METHODS:
        folder = root / method
        folder.mkdir(parents=True)
        pages = []
        for doc in docs:
            for n in range(1, doc["page_count"] + 1):
                pid = f"{doc['pdf_sha256']}:p{n}"
                tables = [{"bbox": [], "rows": [["staff@example.org"]]}] if method == "C" and n == 2 else []
                pages.append({"doc_id": doc["doc_id"], "page": n, "page_id": pid, "text": f"page {n}", "tables": tables, "flags": []})
        (folder / "pages.jsonl").write_bytes(encode_jsonl(pages))
        (folder / "documents.jsonl").write_bytes(encode_jsonl(docs))
        (folder / "page_methods.jsonl").write_bytes(encode_jsonl(
            {"page_id": p["page_id"], "route": method, "ocr": {"candidate_text": "unpublished OCR"}} for p in pages))
        qa = {"question_id": "train:0", "upstream_id": "0", "upstream_split": "train", "upstream_shard": "qa/train-0.parquet",
              "upstream_row": 0, "doc_id": "open.pdf", "pages": [1], "page_ids": [pages[0]["page_id"]],
              "context_sha256": sha256(b"page 1").hexdigest(), "question": "unpublished question", "answer": "unpublished answer"}
        (folder / "train_candidates.jsonl").write_bytes(encode_jsonl([qa, dict(qa, question_id="train:1", pages=[1, 2],
                                                                                page_ids=[p["page_id"] for p in pages[:2]])]))
        (folder / "validation_candidates.jsonl").write_bytes(b"")
    out = tmp_path / "public"
    (root / "comparison.json").write_text(json.dumps({"revision": REVISION, "methods": list(METHODS)}))
    build(root, path, out)
    for file in out.glob("*.zip"):
        with ZipFile(file) as z:
            assert z.testzip() is None
            assert json.loads(z.read("pages.jsonl"))["page"] == 1
            assert json.loads(z.read("documents.jsonl"))["included_pages"] == [1]
            assert json.loads(z.read("documents.jsonl"))["kogl_type"] == 2
            assert json.loads(z.read("train_index.jsonl"))["question_id"] == "train:0"
            for name in z.namelist():
                content = z.read(name)
                assert b"unpublished" not in content and b"held.pdf" not in content and b"staff@example.org" not in content
    build(root, path, out)  # 같은 입력으로 재실행해도 ZIP 바이트가 같다.
