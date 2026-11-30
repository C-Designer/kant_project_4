import pytest

pymupdf = pytest.importorskip("pymupdf")

from scripts.korag_hybrid import extract_hybrid
from scripts.korag_layout import extract_layout
from scripts.korag_pdf import extract_page
from scripts.korag_tables import extract_structured


NO_OCR = {"ocr_selected": False}
NO_TABLE = {"structure_valid": True, "table_regions": [], "tables": []}


def _baseline(text):
    return {"text": text, "flags": [], "tables": []}


def _layout(text, footer=""):
    separated = [{"text": footer}] if footer else []
    return {**_baseline(text), "layout": {"separated": separated, "inserted_tables": 0}}


def test_separated_footers_count_towards_conservation_and_digits_must_match():
    a = _baseline("공고 152명\n-8-")
    b = _layout("공고\n152명", "-8-")
    good = extract_hybrid(None, None, a, b, NO_TABLE, NO_OCR)
    assert good["route"] == "B"
    assert good["hybrid_validation"]["source_coverage"] == 1.0
    damaged = _layout("공고\n153명", "-8-")
    damaged["flags"] = ["unmapped_glyphs"]
    bad = extract_hybrid(None, None, a, damaged, NO_TABLE, NO_OCR)
    assert bad["route"] == "A" and bad["text"] == a["text"]
    assert "digit_counts_changed" in bad["fallback_reasons"]
    assert bad["flags"] == a["flags"]


def test_ocr_precedence_and_rejection_fallback():
    a = _baseline("")
    d = {**_baseline("의결 23명"), "ocr_selected": True, "ocr_accepted": True, "ocr_reasons": []}
    result = extract_hybrid(None, None, a, None, None, d)
    assert result["route"] == "D" and result["text"] == d["text"]
    d.update(ocr_accepted=False, ocr_reasons=["ocr_low_confidence"])
    result = extract_hybrid(None, None, a, None, None, d)
    assert result["route"] == "A" and "ocr_low_confidence" in result["fallback_reasons"]


def test_table_delimiters_exempt_and_invalid_cells_fallback():
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=260, height=180)
        for y in (40, 70, 100):
            page.draw_line((10, y), (210, y))
        for x in (10, 110, 210):
            page.draw_line((x, 40), (x, 100))
        for x, y, value in ((25, 60, "Year"), (125, 60, "Quarter"), (25, 90, "2024"), (125, 90, "14.2")):
            page.insert_text((x, y), value)
        a = extract_page(page, detect_tables=False)
        b = extract_layout(page, set())
        c = extract_structured(page)
        result = extract_hybrid(page, set(), a, b, c, NO_OCR)
        assert result["route"] == "B+C"
        assert "2024 │ 14.2" in result["text"]
        assert result["hybrid_validation"]["result_coverage"] == 1.0
        c["tables"][0]["validated"] = False
        c["tables"][0]["reasons"] = ["table_number_mismatch"]
        c["structure_valid"] = False
        rejected = extract_hybrid(page, set(), a, b, c, NO_OCR)
        assert rejected["route"] == "A" and "table_number_mismatch" in rejected["fallback_reasons"]
