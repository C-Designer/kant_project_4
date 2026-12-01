"""근거 쪽 추출(extract_trial_pages.py)을 확인한다. 원본 PDF 대신 직접 그린 PDF를 쓴다.

실행 (저장소 루트): uv run --group data-prep --group dev pytest experiments/jeongro/261130-preprocessing-comparison -q
"""

import pymupdf

from extract_trial_pages import build_trial_page, split_page_id


def make_pdf_with_bordered_table() -> pymupdf.Document:
    """테두리 선이 있는 3×3 표 하나를 그린 PDF를 만든다."""
    pdf = pymupdf.open()
    page = pdf.new_page(width=400, height=300)
    column_lines_x = [40, 140, 240, 340]
    row_lines_y = [60, 90, 120, 150]
    for x in column_lines_x:
        page.draw_line((x, row_lines_y[0]), (x, row_lines_y[-1]))
    for y in row_lines_y:
        page.draw_line((column_lines_x[0], y), (column_lines_x[-1], y))
    cells = [["Grade", "2025", "2026"], ["S", "172.5%", "180%"], ["A", "125%", "130%"]]
    for row_number, row in enumerate(cells):
        for column_number, cell in enumerate(row):
            position = (column_lines_x[column_number] + 5, row_lines_y[row_number] + 20)
            page.insert_text(position, cell, fontsize=10)
    return pdf


def test_page_id_splits_into_pdf_hash_and_page_number():
    pdf_sha256, page_number = split_page_id("ab12:p3")

    assert pdf_sha256 == "ab12"
    assert page_number == 3


def test_team_functions_restore_a_bordered_table_on_a_trial_page():
    with make_pdf_with_bordered_table() as pdf:
        trial_page = build_trial_page(pdf[0], frozenset(), "test:p1")

    assert trial_page["validated_table_count"] == 1
    assert "Grade │ 2025 │ 2026" in trial_page["table_text"]
    assert "│" not in trial_page["basic_text"]
