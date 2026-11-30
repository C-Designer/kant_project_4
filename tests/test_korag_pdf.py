import unicodedata

import pytest

pymupdf = pytest.importorskip("pymupdf")

from scripts.korag_pdf import clean_text, extract_page


def test_text_preserves_korean_punctuation_numbers_and_columns():
    source = unicodedata.normalize("NFD", "  금액\r\n제3조\t1,250원  (10%)\x00  ")
    assert clean_text(source) == "금액\n제3조\t1,250원  (10%)"


def test_ruled_table_keeps_empty_and_merged_positions():
    with pymupdf.open() as doc:
        page = doc.new_page(width=300, height=200)
        for y in (15, 45, 75, 105):
            page.draw_line((15, y), (195, y))
        for x in (15, 195):
            page.draw_line((x, 15), (x, 105))
        page.draw_line((105, 45), (105, 105))
        page.insert_text((20, 35), "구분", fontname="korea", fontsize=10)
        page.insert_text((20, 65), "일반", fontname="korea", fontsize=10)
        page.insert_text((110, 65), "1,250")
        page.insert_text((20, 95), "기타", fontname="korea", fontsize=10)
        result = extract_page(page)
        assert "1,250" in result["text"]
        assert result["tables"][0]["rows"] == [["구분", None], ["일반", "1,250"], ["기타", ""]]
        skipped = extract_page(page, detect_tables=False)
        assert skipped["text"] == result["text"]
        assert skipped["tables"] == []
        assert "table_detection_skipped" in skipped["flags"]


def test_empty_page_and_single_layout_box():
    with pymupdf.open() as doc:
        page = doc.new_page()
        assert extract_page(page)["flags"] == ["empty_text"]
        page.draw_rect((35, 30, 140, 75))
        page.insert_text((40, 50), "1,000")
        result = extract_page(page)
        assert result["tables"] == []
        assert result["text"] == "1,000"
