"""KoRAG C 방식. PDF 문자와 대조한 표를 본문에서 행·열 순서로 읽게 한다."""

from __future__ import annotations

import re
from collections import Counter

import pymupdf

from scripts.korag_pdf import clean_text, extract_page


_NUMBER = re.compile(r"[0-9]+(?:[.,][0-9]+)*")


def _visible_characters(text: str) -> Counter:
    return Counter(c for c in clean_text(text) if not c.isspace())


def _serialize(rows: list[list]) -> str:
    # 빈 칸과 병합 자리는 열 구분자를 남긴다. 두 상태의 구별은 원본 rows에 남는다.
    return "\n".join(" │ ".join(" ⏎ ".join((cell or "").splitlines()) for cell in row) for row in rows)


def _page_lines(page, boxes):
    """표 내부 자료와 표 외부 본문을 같은 글자의 중심 좌표로 분리한다."""
    lines = []
    table_lines = [[] for _ in boxes]
    flags = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    for block in page.get_text("rawdict", flags=flags)["blocks"]:
        for line in block.get("lines", ()):
            line_box = pymupdf.Rect(line["bbox"])
            candidates = [(n, box) for n, box in enumerate(boxes) if box.intersects(line_box)]
            # 폰트가 바뀌어도 한 줄에 있는 기관명·괄호·숫자를 이어 붙인다.
            runs = []
            for span in line["spans"]:
                for char in span["chars"]:
                    x0, y0, x1, y1 = char["bbox"]
                    x, y = (x0 + x1) / 2, (y0 + y1) / 2
                    owner = next((n for n, b in candidates if b.x0 <= x < b.x1 and b.y0 <= y < b.y1), None)
                    if not runs or runs[-1][0] != owner:
                        runs.append((owner, (y0, x0), []))
                    runs[-1][2].append(char["c"])
            fragments = []
            for n, pos, chars in runs:
                text = "".join(chars)
                fragments.append((n, pos, text))
                if n is not None:
                    table_lines[n].append(text)
            lines.append(fragments)
    return lines, table_lines


def extract_structured(page: pymupdf.Page, *, base=None) -> dict:
    """표의 구조화 지문, 원본 셀 행렬, 검토 표시, 검증된 교체 영역을 돌려준다.

    base는 같은 PDF 페이지에서 korag_pdf.extract_page로 얻은 결과를 재사용한다.
    table_regions의 bbox는 page.get_text()와 같은 비회전 PDF 페이지 좌표다.
    structure_valid는 탐지된 모든 표에서 영역의 비공백 문자와 숫자 표기가 각각
    보존되고 영역끼리 겹치지 않았는지 나타낸다. 표의 의미 검수는 별도로 한다.
    """
    base = extract_page(page) if base is None else base
    flags = list(base["flags"])
    original_tables = base["tables"]
    result = {
        "text": base["text"], "tables": [], "flags": flags, "table_regions": [],
        "structure_valid": not any(f.startswith("table_extraction_error") or f == "table_detection_skipped" for f in flags),
        "structured_table_count": 0,
    }
    if not original_tables:
        return result

    boxes = [pymupdf.Rect(t["bbox"]) for t in original_tables]
    if page.rotation:
        # find_tables 검출기는 페이지를 회전된 표시 방향으로 펼쳐 경계와 셀을 찾는다.
        boxes = [box * page.derotation_matrix for box in boxes]
    lines, table_lines = _page_lines(page, boxes)
    replacements = {}
    for n, (table, box) in enumerate(zip(original_tables, boxes)):
        rows = table["rows"]
        cells = [cell for row in rows for cell in row if cell]
        parsed = "\n".join(cells)
        source = "\n".join(table_lines[n])
        reasons = []
        if any(i != n and b.intersects(box) for i, b in enumerate(boxes)):
            reasons.append("overlapping_table_regions")
        if not source.strip() or _visible_characters(source) != _visible_characters(parsed):
            reasons.append("table_character_mismatch")
        if Counter(_NUMBER.findall(source)) != Counter(_NUMBER.findall(parsed)):
            reasons.append("table_number_mismatch")
        review = []
        if any(cell is None for row in rows for cell in row):
            review.append("merged_or_unresolved_cells")
        if any("\n" in cell for cell in cells):
            review.append("multiline_cells")
        result["tables"].append({**table, "bbox": list(box), "validated": not reasons, "reasons": reasons, "review": review})
        for reason in reasons:
            if reason not in flags:
                flags.append(reason)
        if reasons:
            result["structure_valid"] = False
        else:
            text = _serialize(rows)
            replacements[n] = ((box.y0, box.x0), text)
            result["table_regions"].append({"bbox": list(box), "text": text})

    result["structured_table_count"] = len(replacements)
    if not replacements:
        return result
    items = list(replacements.values())
    for line in lines:
        # 한 줄에 좌측 설명·표·우측 설명이 있어도 검증된 표 안의 글자만 제거한다.
        parts = []
        position = None
        for owner, pos, text in line:
            if owner in replacements:
                if parts:
                    items.append((position, "".join(parts)))
                parts, position = [], None
            else:
                if not parts:
                    position = pos
                parts.append(text)
        if parts:
            items.append((position, "".join(parts)))
    result["text"] = "\n".join(clean_text(s) for _, s in sorted(items, key=lambda item: item[0]) if s.strip())
    return result
