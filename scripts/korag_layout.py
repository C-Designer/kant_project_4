"""KoRAG PDF의 반복 여백을 분리하고 물리 좌표에 따라 본문 읽기 순서를 정한다."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from statistics import median

import pymupdf

from scripts.korag_pdf import clean_text


# 이미지는 읽지 않는다. 모든 사각형은 회전을 적용하기 전 PDF 페이지 좌표다.
TEXT_FLAGS = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES
PAGE_NUMBER = re.compile(r"[-–—·(\[]*\s*(\d{1,5})\s*(?:쪽|면)?\s*[-–—·)\]]*")


@dataclass
class Line:
    text: str
    bbox: tuple[float, float, float, float]
    block: int


def _edge_key(text, bbox, page):
    width, height = page.cropbox.width, page.cropbox.height
    x, y = (bbox[0] + bbox[2]) / 2 / width, (bbox[1] + bbox[3]) / 2 / height
    if y > 0.075 and y < 0.925:
        return None
    zone = "header" if y <= 0.075 else "footer"
    text = " ".join(text.split())
    folio = PAGE_NUMBER.fullmatch(text)
    if folio:
        # 물리 페이지와 인쇄 쪽수 간 차이가 여러 쪽에서 같아야 쪽 번호로 인정한다.
        signature = ("page_number", int(folio.group(1)) - (page.number + 1))
    elif 3 <= len(text) <= 160 and any(c.isalpha() for c in text):
        signature = ("running_text", text)
    else:
        return None
    return (zone, round(y * 60), round(x * 8), signature)


def build_layout_profile(pdf) -> frozenset:
    """문서 전체에서 같은 위치에 반복되는 여백 문자열·연속 쪽 번호를 찾는다."""
    if len(pdf) < 3:
        return frozenset()
    occurrences = defaultdict(list)
    for page in pdf:
        seen = set()
        blocks = page.get_text("dict", flags=TEXT_FLAGS)["blocks"]
        for block in blocks:
            for line in block.get("lines", []):
                text = "".join(span["text"] for span in line["spans"])
                key = _edge_key(clean_text(text), line["bbox"], page)
                if key:
                    seen.add(key)
        for key in seen:
            occurrences[key].append(page.number)
    # 홀수/짝수 표제와 긴 편람의 장별 반복 표제도 인식한다. 한 페이지에서
    # 같은 문구가 여러 번 나오더라도 출현 페이지 수는 한 번만 센다.
    return frozenset(
        key for key, pages in occurrences.items()
        if len(pages) >= 3 and (
            len(pages) >= len(pdf) * 0.30 or any(b - a <= 5 for a, b in zip(pages, pages[2:]))
        )
    )


def _source_lines(page, regions):
    """표 안의 글자만 위치로 분리한다. 표를 가로지르는 행의 나머지 글자는 보존한다."""
    lines, covered = [], set()
    for block in page.get_text("rawdict", flags=TEXT_FLAGS)["blocks"]:
        for line in block.get("lines", []):
            chars = [c for span in line["spans"] for c in span["chars"]]
            if not regions:
                text = clean_text("".join(c["c"] for c in chars))
                if text:
                    lines.append(Line(text, tuple(line["bbox"]), block["number"]))
                continue
            outside = []
            for char in chars:
                x0, y0, x1, y1 = char["bbox"]
                x, y = (x0 + x1) / 2, (y0 + y1) / 2
                region = next((i for i, (box, _) in enumerate(regions) if box.contains((x, y))), None)
                if region is None:
                    outside.append(char)
                    continue
                if char["c"].strip():
                    covered.add(region)
                _append_fragment(lines, outside, block["number"])
                outside.clear()
            _append_fragment(lines, outside, block["number"])
    return lines, covered


def _append_fragment(lines, chars, block):
    text = clean_text("".join(c["c"] for c in chars))
    if not text:
        return
    boxes = [c["bbox"] for c in chars]
    bbox = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    lines.append(Line(text, bbox, block))


def _table_boxes(table_regions, page):
    boxes = []
    bounds = pymupdf.Rect(0, 0, page.cropbox.width, page.cropbox.height)
    for item in table_regions:
        box = pymupdf.Rect(item["bbox"])
        text = clean_text(item["text"])
        if (
            box.is_empty or not all(math.isfinite(v) for v in box) or not bounds.contains(box)
            or not text or any(box.intersects(other) for other, _ in boxes)
        ):
            return None
        boxes.append((box, text))
    return boxes


def _two_columns(lines, cut, width):
    left = [l for l in lines if l.bbox[2] <= cut]
    right = [l for l in lines if l.bbox[0] >= cut]
    # 짧은 표 셀과 목록 번호 몇 개가 세로 열로 오인되는 것을 줄인다.
    def prose(group):
        return [l for l in group if l.bbox[2] - l.bbox[0] >= .10 * width and sum(c.isalpha() for c in l.text) >= 6]
    a, b = prose(left), prose(right)
    if min(len(a), len(b)) < 3:
        return None
    if min(l.bbox[0] for l in right) - max(l.bbox[2] for l in left) < .018 * width:
        return None
    upper = max(min(l.bbox[1] for l in group) for group in (a, b))
    lower = min(max(l.bbox[3] for l in group) for group in (a, b))
    min_height = min(max(l.bbox[3] for l in group) - min(l.bbox[1] for l in group) for group in (a, b))
    if lower - upper < .5 * min_height:
        return None
    top = min(l.bbox[1] for group in (a, b) for l in group)
    bottom = max(l.bbox[3] for group in (a, b) for l in group)
    return min(len(a), len(b)), top, bottom


def _reading_order(lines, width):
    """전폭 문단은 위에서 아래로, 세로 구간이 겹치는 두 단은 왼쪽 단부터 읽는다."""
    lines = sorted(lines, key=lambda l: (round(l.bbox[1] / 2), l.bbox[0], l.bbox[1]))
    best_score, best, best_sections = 0, lines, 0
    for fraction in (.50, .46, .54, .42, .58):
        cut = width * fraction
        ordered, band, score, sections = [], [], 0, 0
        # 양쪽 단을 가로지르는 제목이나 표가 있으면 그 위·아래를 따로 판별한다.
        for line in [*lines, None]:
            if line is not None and not line.bbox[0] < cut < line.bbox[2]:
                band.append(line)
                continue
            columns = _two_columns(band, cut, width)
            if columns:
                strength, top, bottom = columns
                above, inside, below = [], [], []
                for item in band:
                    center = (item.bbox[1] + item.bbox[3]) / 2
                    if center < top:
                        above.append(item)
                    elif center > bottom:
                        below.append(item)
                    else:
                        inside.append(item)
                ordered.extend(above)
                ordered.extend(l for l in inside if l.bbox[2] <= cut)
                ordered.extend(l for l in inside if l.bbox[2] > cut)
                ordered.extend(below)
                score += strength
                sections += 1
            else:
                ordered.extend(band)
            band = []
            if line is not None:
                ordered.append(line)
        if score > best_score:
            best_score, best, best_sections = score, ordered, sections
    return best, best_sections


def _paragraphs(lines):
    if not lines:
        return ""
    line_height = median(l.bbox[3] - l.bbox[1] for l in lines)
    parts = [lines[0].text]
    for before, after in zip(lines, lines[1:]):
        a, b = before.bbox, after.bbox
        if abs((a[3] + a[1]) - (b[3] + b[1])) <= .55 * line_height and b[0] >= a[2]:
            joiner = "\t"
        elif before.block == after.block and b[1] >= a[1] and b[1] - a[3] <= .8 * line_height:
            joiner = "\n"
        else:
            joiner = "\n\n"
        parts.extend((joiner, after.text))
    return "".join(parts)


def extract_layout(page, profile, *, table_regions=()) -> dict:
    """B 본문·분리 여백을 반환한다. E는 bbox/text 표를 넣어 같은 읽기 순서를 쓸 수 있다.

    표 영역이 겹치거나 본문 글자와 대응하지 않으면 원문 행을 살리고
    unsafe_table_replacement를 알린다. separated에는 제거한 원문과 위치를 기록한다.
    """
    flags = []
    regions = _table_boxes(table_regions, page)
    if regions is None:
        flags.append("unsafe_table_replacement")
        regions = []
    lines, covered = _source_lines(page, regions)
    if len(covered) != len(regions):
        flags.append("unsafe_table_replacement")
        lines, _ = _source_lines(page, [])
        regions = []
    body, separated = [], []
    for line in lines:
        key = _edge_key(line.text, line.bbox, page)
        if key and key in profile:
            separated.append({"zone": key[0], "kind": key[3][0], "text": line.text, "bbox": list(line.bbox)})
        else:
            body.append(line)
    for i, (box, text) in enumerate(regions):
        body.append(Line(text, tuple(box), -i-1))
    ordered, sections = _reading_order(body, page.cropbox.width)
    text = _paragraphs(ordered)
    if not text:
        flags.append("empty_text")
    elif len(text) < 30:
        flags.append("sparse_text")
    bad = sum(c == "\ufffd" or unicodedata.category(c) == "Co" for c in text)
    if bad:
        flags.append("unmapped_glyphs")
        if bad >= .2 * sum(not c.isspace() for c in text):
            flags.append("unreadable_text")
    return {
        "text": text, "tables": [], "flags": flags,
        "layout": {"separated": separated, "two_column_sections": sections, "inserted_tables": len(regions)},
    }
