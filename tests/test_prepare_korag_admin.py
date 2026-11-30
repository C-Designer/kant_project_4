import pytest

pa = pytest.importorskip("pyarrow")
pymupdf = pytest.importorskip("pymupdf")
tokenizers = pytest.importorskip("tokenizers")
import pyarrow.parquet as pq

from scripts.download_korag_admin import FILES
from scripts.korag_corpus import build_corpus
from scripts.prepare_korag_admin import finish, jsonl, read_qa, requested_pages


def one_page_pdf(text):
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 40), text)
        return pdf.tobytes()


def question(raw_id, source, pages, content):
    return {
        "category": "administration", "id": raw_id, "source": source, "pages": pages,
        "question": {"content": content, "type": "정보 추출", "noised_questions": []},
        "answer": "100",
    }


def test_candidate_provenance_incomplete_evidence_and_train_document_overlap(tmp_path):
    raw = tmp_path / "raw"
    output = tmp_path / "processed"
    shared_pdf = one_page_pdf("Original 100")
    sources = {
        "train": [("학습.pdf", one_page_pdf("Training 100")), ("공고.pdf", shared_pdf)],
        "validation": [("공고 사본.pdf", shared_pdf), ("평가.pdf", one_page_pdf("Held out 100"))],
    }
    questions = {
        "train": [
            question("3792", "학습.pdf", [1], "첫 번째 질문"),
            question("3792", "학습.pdf", [1], "두 번째 질문"),
            question("9191", " 공고.pdf\n", [1, -10], "근거가 일부만 있는 질문"),
        ],
        "validation": [
            question("1", "공고 사본.pdf", [1], "학습 원본과 같은 근거"),
            question("2", "평가.pdf", [1], "독립 문서 질문"),
        ],
    }
    for name in FILES:
        path = raw / name
        if path.suffix != ".parquet":
            continue
        split = path.name.split("-")[0]
        rows = questions[split] if name.startswith("qa/") else [
            {"category": "administration", "name": title, "content": blob} for title, blob in sources[split]
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), path)
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.save(str(raw / "tokenizer.json"))

    qa = read_qa(raw)
    corpus = build_corpus(raw, output, requested_pages(qa), workers=1)
    result = finish(raw, output, qa, corpus)

    train = list(jsonl(output / "train_candidates.jsonl"))
    assert [r["upstream_id"] for r in train] == ["3792", "3792"]
    assert len({r["question_id"] for r in train}) == 2
    assert {r["question"] for r in train} == {"첫 번째 질문", "두 번째 질문"}
    excluded = {r["upstream_id"]: r for r in jsonl(output / "excluded.jsonl")}
    assert excluded["9191"]["pages"] == [1, -10]
    assert excluded["9191"]["reasons"] == ["out_of_range_page"]
    assert "context" not in excluded["9191"]
    assert excluded["1"]["reasons"] == ["train_document_overlap"]
    assert [r["upstream_id"] for r in jsonl(output / "validation_candidates.jsonl")] == ["2"]
    assert result["verification"]["verified_raw_questions"] == 5
