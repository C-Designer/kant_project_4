import pytest

pymupdf = pytest.importorskip("pymupdf")

from scripts.korag_pdf import extract_page
from scripts.korag_tables import extract_structured


def _page_with_table(pdf):
    page = pdf.new_page(width=250, height=220)
    page.insert_text((20, 25), "Annual figures (unit: won)")
    for y in (50, 85, 120, 155):
        page.draw_line((15, y), (215, y))
    for x in (15, 215):
        page.draw_line((x, 50), (x, 155))
    page.draw_line((110, 85), (110, 155))
    page.insert_text((20, 73), "Total")
    page.insert_text((20, 108), "2023")
    page.insert_text((120, 108), "1,250")
    page.insert_text((20, 143), "2024")
    page.insert_text((20, 190), "* Audited 2025.")
    return page


def test_table_rows_placed_in_context_once_with_narrative_units_and_footnote():
    with pymupdf.open() as pdf:
        page = _page_with_table(pdf)
        result = extract_structured(page)
        assert result["structure_valid"] and result["structured_table_count"] == 1
        assert result["tables"][0]["rows"] == [["Total", None], ["2023", "1,250"], ["2024", ""]]
        text = result["text"]
        assert text.index("(unit: won)") < text.index("2023 │ 1,250") < text.index("* Audited 2025.")
        assert text.count("1,250") == 1
        assert result["table_regions"][0]["text"].splitlines()[1] == "2023 │ 1,250"


def test_mismatched_digits_do_not_replace_the_grounded_pdf_text():
    with pymupdf.open() as pdf:
        page = _page_with_table(pdf)
        base = extract_page(page)
        base["tables"][0]["rows"][1][1] = "1,520"
        result = extract_structured(page, base=base)
        assert not result["structure_valid"]
        assert result["table_regions"] == []
        assert "table_number_mismatch" in result["flags"]
        assert result["text"] == base["text"]


def test_missing_data_is_distinct_from_no_detected_tables():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((20, 20), "Plain prose.")
        assert extract_structured(page)["structure_valid"]
        base = extract_page(page, detect_tables=False)
        assert not extract_structured(page, base=base)["structure_valid"]
