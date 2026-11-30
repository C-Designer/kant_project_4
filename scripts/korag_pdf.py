"""KoRAG 행정 PDF 한 페이지의 본문과 선으로 구분된 표를 추출한다."""

from __future__ import annotations

import re
import unicodedata

import pymupdf


_CONTROLS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(text: str) -> str:
    """줄바꿈과 유니코드 조합을 통일하고 내부 공백·기호·숫자는 유지한다."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", _CONTROLS.sub("", text)).strip()


def _could_have_grid(paths: list[dict]) -> bool:
    # 표가 될 만큼의 가로·세로 경계가 있는 페이지에서만 표 검출기를 실행한다.
    horizontal, vertical = set(), set()
    for path in paths:
        for item in path["items"]:
            if item[0] == "l":
                start, end = item[1:3]
                if abs(start.y - end.y) < 1 and abs(start.x - end.x) > 3:
                    horizontal.add(round(start.y))
                if abs(start.x - end.x) < 1 and abs(start.y - end.y) > 3:
                    vertical.add(round(start.x))
            elif item[0] == "re":
                rect = item[1]
                if rect.width > 3:
                    horizontal.update((round(rect.y0), round(rect.y1)))
                if rect.height > 3:
                    vertical.update((round(rect.x0), round(rect.x1)))
            elif item[0] == "qu":
                # 회전 또는 기울어진 사각형 여부는 검출기에 맡긴다.
                return True
        if len(horizontal) >= 3 and len(vertical) >= 3:
            return True
    return False


def _table_data(page: pymupdf.Page) -> list[dict]:
    paths = page.get_drawings()
    if not _could_have_grid(paths):
        return []

    # 회전 페이지에서 PyMuPDF가 회전을 풀면 미리 읽은 선 좌표계와 달라진다.
    finder = page.find_tables(strategy="lines_strict", paths=None if page.rotation else paths)
    if finder is None:
        # PyMuPDF는 표 처리 내부 오류가 발생하면 None을 반환하기도 한다.
        raise RuntimeError("PyMuPDF table finder failed")
    tables = []
    for table in finder.tables:
        if min(table.row_count, table.col_count) < 2:
            continue
        # None은 병합 등으로 별도 셀이 식별되지 않은 자리, ""는 빈 셀이다.
        rows = [
            [None if cell is None else clean_text(cell) for cell in row]
            for row in table.extract()
        ]
        filled_rows = sum(any(row) for row in rows)
        filled_columns = sum(any(column) for column in zip(*rows))
        if min(filled_rows, filled_columns) < 2:
            continue
        tables.append({"bbox": list(table.bbox), "rows": rows})
    return sorted(tables, key=lambda table: (table["bbox"][1], table["bbox"][0]))


def native_page(page: pymupdf.Page, *, sort: bool = False) -> dict:
    """PDF 텍스트층의 문자와 원래 기록 순서를 보존한다. sort는 기존 좌표 정렬용이다."""
    original = page.get_text("text", sort=sort)
    text = clean_text(original)
    if not text:
        return {"text": "", "tables": [], "flags": ["empty_text"]}
    flags = []
    if _CONTROLS.search(original):
        flags.append("control_characters")
    if len(text) < 30:
        flags.append("sparse_text")
    bad = sum(ch == "\ufffd" or unicodedata.category(ch) == "Co" for ch in text)
    if bad:
        flags.append("unmapped_glyphs")
        if bad >= 0.2 * sum(not ch.isspace() for ch in text):
            flags.append("unreadable_text")
    return {"text": text, "tables": [], "flags": flags}


def extract_page(page: pymupdf.Page, *, detect_tables: bool = True) -> dict:
    """읽기 순서로 정렬한 텍스트, 표별 좌표·행렬, 검토 사유를 반환한다.

    본문에는 표 안의 글자도 남긴다. tables는 경계가 있는 표의 추가 구조이고
    좌표는 PyMuPDF 페이지 좌표(포인트)다. 테두리 없는 표·이미지의 구조나
    병합된 셀의 의미는 추정하지 않는다. empty_text 또는 unreadable_text가
    있으면 해당 페이지를 자동으로 문항의 근거로 채택하지 않는다. 표 검출을
    생략하면 table_detection_skipped를 남기며, 일반 본문 추출은 동일하다.
    """
    result = native_page(page, sort=True)
    text, flags = result["text"], result["flags"]
    if not text:
        return result
    if not detect_tables:
        return {"text": text, "tables": [], "flags": [*flags, "table_detection_skipped"]}
    try:
        tables = _table_data(page)
    except (RuntimeError, ValueError, IndexError) as exc:
        # 본문은 보존하고, 표가 완전하지 않을 수 있는 페이지를 추적한다.
        flags.append(f"table_extraction_error_{type(exc).__name__}")
        tables = []
    return {"text": text, "tables": tables, "flags": flags}
