"""KoRAG E 방식. OCR 대상, 표, 본문 순으로 경로를 고르고 검증 실패 시 A로 복귀한다."""

from __future__ import annotations

import unicodedata
from collections import Counter

from scripts.korag_layout import extract_layout


MIN_CONTENT_COVERAGE = 0.995


def _characters(text):
    return Counter(c for c in unicodedata.normalize("NFC", text) if not c.isspace())


def _conservation(source, layout, structured):
    """표 구분 기호와 여백 분리에 의한 차이를 보정하고 원문과 양방향 비교한다."""
    original = _characters(source)
    obtained = _characters(layout["text"])
    for separated in layout["layout"]["separated"]:
        obtained.update(_characters(separated["text"]))
    if structured:
        for table, region in zip(structured["tables"], structured["table_regions"], strict=True):
            obtained.subtract(_characters(region["text"]))
            for row in table["rows"]:
                for cell in row:
                    if cell:
                        obtained.update(_characters(cell))

    overlap = sum((original & obtained).values())
    source_size = original.total()
    result_size = obtained.total()
    digit_delta = {c: obtained[c] - original[c] for c in original.keys() | obtained.keys()
                   if c.isdigit() and original[c] != obtained[c]}
    source_coverage = overlap / source_size if source_size else float(not result_size)
    result_coverage = overlap / result_size if result_size > 0 else float(not source_size)
    reasons = []
    if source.strip() and not layout["text"].strip():
        reasons.append("empty_layout_body")
    if digit_delta:
        reasons.append("digit_counts_changed")
    if any(count < 0 for count in obtained.values()):
        reasons.append("missing_inserted_table_characters")
    if min(source_coverage, result_coverage) < MIN_CONTENT_COVERAGE:
        reasons.append("visible_character_coverage_below_threshold")
    metrics = {
        "source_characters": source_size, "result_characters": result_size,
        "source_coverage": round(source_coverage, 6), "result_coverage": round(result_coverage, 6),
        "min_coverage": MIN_CONTENT_COVERAGE, "digit_counts_match": not digit_delta,
    }
    return metrics, reasons


def _result(page_data, route, attempted, reasons=(), metrics=None):
    return {
        **page_data, "route": route, "fallback_reasons": list(dict.fromkeys(reasons)),
        "hybrid_validation": {"attempted": attempted, **(metrics or {})},
    }


def extract_hybrid(page, profile, a, b, c, d) -> dict:
    """A/B/C/D의 해당 페이지 결과로 E 본문, 사용 경로, 검증 수치와 복귀 사유를 반환한다."""
    if d["ocr_selected"]:
        if d["ocr_accepted"] and d["text"].strip():
            return _result(d, "D", "D", metrics={"ocr_accepted": True})
        return _result(a, "A", "D", ["ocr_rejected", *d["ocr_reasons"]], {"ocr_accepted": False})

    if not c["structure_valid"]:
        errors = [reason for table in c["tables"] for reason in table["reasons"]]
        errors.extend(f for f in c["flags"] if f.startswith("table_extraction_error") or f == "table_detection_skipped")
        return _result(a, "A", "B+C", ["table_validation_failed", *errors])
    regions = c["table_regions"]
    if len(regions) != len(c["tables"]) or any(not t["validated"] for t in c["tables"]):
        return _result(a, "A", "B+C", ["incomplete_validated_tables"])
    route = "B+C" if regions else "B"
    layout = extract_layout(page, profile, table_regions=regions) if regions else b
    if "unsafe_table_replacement" in layout["flags"] or layout["layout"]["inserted_tables"] != len(regions):
        return _result(a, "A", route, ["unsafe_table_replacement"])
    metrics, reasons = _conservation(a["text"], layout, c if regions else None)
    if reasons:
        return _result(a, "A", route, reasons, metrics)
    return _result({**layout, "tables": c["tables"]}, route, route, metrics=metrics)
