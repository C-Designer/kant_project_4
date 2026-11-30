import pytest

pymupdf = pytest.importorskip("pymupdf")
pytest.importorskip("pyarrow")
from scripts.korag_ocr import apply_ocr, evaluate_ocr, ocr_trigger


def response(text, confidence=0.95):
    return {"lines": [{"text": text, "confidence": confidence, "bbox": [0.1, 0.2, 0.8, 0.3]}]}


def test_low_confidence_and_changed_native_number_fall_back_with_candidate():
    base = {"text": "2022년", "flags": ["sparse_text"], "tables": []}
    result = evaluate_ocr(base["text"], "sparse", response("2023년 공시", confidence=0.5))
    assert set(result["reasons"]) == {"native_number_missing", "low_confidence"}
    applied = apply_ocr(base, result)
    assert applied["text"] == base["text"] and applied["ocr"]["candidate_text"] == "2023년 공시"
    assert base["flags"] == ["sparse_text"]


def test_empty_layer_is_replaced_and_keeps_number_review_flag():
    base = {"text": "", "flags": ["empty_text"], "tables": []}
    evaluated = evaluate_ocr("", "empty", response("공시 의무 12회"))
    rendered = apply_ocr(base, evaluated)
    assert rendered["text"] == "공시 의무 12회"
    assert rendered["ocr"]["native_text"] == "" and "empty_text" not in rendered["flags"]
    assert "ocr_numbers_review" in rendered["flags"]
    assert apply_ocr(base, None) == base


def test_empty_sparse_bad_and_readable_text_triggers():
    with pymupdf.open() as doc:
        page = doc.new_page()
        assert ocr_trigger(page, "") == "empty"
        assert ocr_trigger(page, "문 서 제 목") == "sparse"
        assert ocr_trigger(page, "읽" * 28 + "\ufffd" * 11) == "unreadable"
        assert ocr_trigger(page, "정상 본문" * 20) is None


def test_empty_or_unchanged_output_keeps_native_text():
    assert evaluate_ocr("", "empty", {"lines": []})["reasons"] == ["no_text"]
    assert evaluate_ocr("제1호", "sparse", response("제 1호"))["reasons"] == ["unchanged"]
