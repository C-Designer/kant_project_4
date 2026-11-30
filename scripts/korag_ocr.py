"""KoRAG의 빈 쪽·희소한 텍스트층·스캔에 로컬 Apple Vision OCR을 적용한다."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unicodedata

import pymupdf

from scripts.download_korag_admin import DEFAULT_RAW, FILES, REVISION, checksum
from scripts.korag_corpus import _stage_sources
from scripts.korag_pdf import clean_text

DEFAULT_CACHE = DEFAULT_RAW.parents[1] / "processed/.korag-ocr-cache"
CACHE_VERSION = "vision-ko-en-r3-v1"
SWIFT_SOURCE = Path(__file__).with_name("korag_vision.swift")
DPI = 180
MIN_CONFIDENCE = 0.65
DIGITS = re.compile(r"\d+(?:[,.]\d+)*")


def ocr_trigger(page, native):
    """하나의 대표 사유를 반환한다. 순서에 따라 앞 사유가 우선한다."""
    compact = "".join(native.split())
    if not compact:
        return "empty"
    if len(compact) < 30:
        return "sparse"
    if sum(c == "\ufffd" or unicodedata.category(c) == "Co" for c in compact) >= 0.20 * len(compact):
        return "unreadable"
    bounds = page.rect * page.derotation_matrix
    for image in page.get_image_info():
        box = pymupdf.Rect(image["bbox"]) & bounds
        if box.get_area() >= 0.55 * bounds.get_area():
            if len(compact) < 200 or len("".join(page.get_textbox(box).split())) < 45:
                return "image_dominant"
    return None


def evaluate_ocr(native, trigger, response):
    lines = [
        {"text": clean_text(row["text"]), "confidence": round(row["confidence"], 4),
         "bbox": [round(p, 5) for p in row["bbox"]]}
        for row in response.get("lines", []) if row["text"].strip()
    ]
    text = "\n".join(line["text"] for line in lines)
    length = sum(len(line["text"]) for line in lines)
    confidence = sum(len(line["text"]) * line["confidence"] for line in lines) / length if length else 0.0
    native_compact, compact = "".join(native.split()), "".join(text.split())
    problems = []
    if response.get("error"):
        problems.append("engine_error")
    elif not text:
        problems.append("no_text")
    else:
        if confidence < MIN_CONFIDENCE:
            problems.append("low_confidence")
        if sum(c.isalnum() for c in text) < 2:
            problems.append("insufficient_text")
        if compact == native_compact:
            problems.append("unchanged")
        if trigger != "unreadable" and native_compact:
            missing_numbers = set(DIGITS.findall(native)) - set(DIGITS.findall(text))
            if missing_numbers:
                problems.append("native_number_missing")
            # 쓸 수 있는 텍스트층에서 OCR이 원래의 문자·문맥을 버리는 경우 보류한다.
            native_pairs = set(zip(native_compact, native_compact[1:]))
            recognized_pairs = set(zip(compact, compact[1:]))
            if len(native_compact) >= 8 and len(native_pairs & recognized_pairs) / len(native_pairs) < 0.65:
                problems.append("native_text_loss")
    return {"trigger": trigger, "accepted": not problems, "text": text, "confidence": round(confidence, 4),
            "lines": lines, "reasons": problems, "engine_error": response.get("error")}


def apply_ocr(base, record):
    """OCR 채택 시 텍스트를 교체하고, 보류 시 원래 본문과 대체 후보를 보존한다."""
    if record is None:
        return dict(base)
    result = dict(base)
    result["ocr"] = {k: record[k] for k in ("trigger", "accepted", "confidence", "reasons", "engine_error")}
    result["ocr"]["engine_version"] = CACHE_VERSION
    if not record["accepted"]:
        result["ocr"]["candidate_text"] = record["text"]
        result["flags"] = list(dict.fromkeys([*base["flags"], "ocr_fallback"]))
        return result
    result["ocr"]["native_text"] = base["text"]
    result["text"] = record["text"]
    result["tables"] = []
    flags = ["ocr_applied", "ocr_review_required"]
    if DIGITS.search(record["text"]):
        flags.append("ocr_numbers_review")
    if any(line["confidence"] < MIN_CONFIDENCE for line in record["lines"]):
        flags.append("ocr_low_confidence_line")
    if len(record["text"]) < 30:
        flags.append("sparse_text")
    result["flags"] = flags
    return result


def _write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _cache_signature():
    return {"version": CACHE_VERSION, "dataset_revision": REVISION, "macos_build": platform.version(),
            "pymupdf": pymupdf.VersionBind, "dpi": DPI, "minimum_confidence": MIN_CONFIDENCE,
            "recognition_languages": ["ko-KR", "en-US"], "language_correction": False,
            "swift_sha256": checksum(SWIFT_SOURCE)}


def load_ocr_cache(cache_dir=DEFAULT_CACHE):
    """검증된 캐시의 1-based '<PDF SHA>:p<쪽>' → OCR 결과 매핑."""
    root = Path(cache_dir) / CACHE_VERSION
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["signature"] != _cache_signature() or checksum(root / "records.jsonl") != manifest["records_sha256"]:
        raise ValueError(f"OCR cache signature/hash mismatch: {root}")
    records = {}
    with (root / "records.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            records[row["page_id"]] = row
    if len(records) != manifest["selected_pages"]:
        raise ValueError(f"OCR cache count mismatch: {root}")
    return records


def _scan_and_render(work, origins):
    images = work / "images"
    images.mkdir()
    jobs = []
    seen_pages = 0
    for digest in sorted(origins):
        with pymupdf.open(work / f"{digest}.pdf") as pdf:
            for page in pdf:
                seen_pages += 1
                native = clean_text(page.get_text("text", sort=False))
                trigger = ocr_trigger(page, native)
                if trigger is None:
                    continue
                number = page.number + 1
                filename = images / f"{digest}-{number}.png"
                page.get_pixmap(dpi=DPI, alpha=False).save(str(filename))
                jobs.append((f"{digest}:p{number}", native, trigger, filename))
    return seen_pages, jobs


def _recognize_batch(helper, jobs):
    """프로세스당 Vision을 한 번 시작한다. 응답 순서는 입력 페이지 순서와 같다."""
    request = "".join(f"{image}\n" for _, _, _, image in jobs)
    run = subprocess.run([str(helper)], input=request, capture_output=True, text=True, check=True)
    responses = [json.loads(line) for line in run.stdout.splitlines()]
    if len(responses) != len(jobs):
        raise RuntimeError(f"OCR returned {len(responses)} of {len(jobs)} pages")
    return [dict(page_id=page_id, **evaluate_ocr(native, trigger, response))
            for (page_id, native, trigger, _), response in zip(jobs, responses, strict=True)]


def prepare_ocr_cache(raw_dir=DEFAULT_RAW, cache_dir=DEFAULT_CACHE, workers=3):
    if workers < 1:
        raise ValueError("OCR workers must be positive")
    cache_dir = Path(cache_dir)
    raw_dir = Path(raw_dir)
    source_paths = tuple(raw_dir / name for name in FILES if name.startswith("sources/"))
    for path in source_paths:
        if checksum(path) != FILES[path.relative_to(raw_dir).as_posix()]:
            raise ValueError(f"Unexpected input SHA-256: {path}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    root = cache_dir / CACHE_VERSION
    if (root / "manifest.json").exists():
        return load_ocr_cache(cache_dir)
    if platform.system() != "Darwin" or shutil.which("swiftc") is None:
        raise RuntimeError("Building the Korean OCR cache requires macOS Vision and swiftc.")
    with TemporaryDirectory(dir=cache_dir) as tmp:
        work = Path(tmp)
        helper = work / "recognize"
        subprocess.run(["swiftc", "-module-cache-path", str(work / "swift-modules"), str(SWIFT_SOURCE), "-o", str(helper)],
                       check=True)
        engine = json.loads(subprocess.check_output([str(helper), "--version"], text=True))
        pages, jobs = _scan_and_render(work, _stage_sources(source_paths, work))
        print(f"OCR selected {len(jobs)} of {pages} pages for {engine['engine']}", flush=True)
        # 여러 PDF의 OCR을 겹쳐 실행하고 완료 후 SHA·쪽 번호로 정렬한다.
        chunks = [jobs[i::workers] for i in range(workers) if jobs[i::workers]]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = [row for batch in pool.map(lambda chunk: _recognize_batch(helper, chunk), chunks) for row in batch]
        if results and all("engine_error" in r["reasons"] for r in results):
            raise RuntimeError(f"OCR engine failed on every page: {results[0]['engine_error']}")
        records = sorted(results, key=lambda row: row["page_id"])
        out = work / "result"
        out.mkdir()
        with (out / "records.jsonl").open("w", encoding="utf-8") as stream:
            for row in records:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
        manifest = {"signature": _cache_signature(), "engine": engine, "scanned_pages": pages,
                    "selected_pages": len(records), "accepted_pages": sum(r["accepted"] for r in records),
                    "triggers": dict(Counter(r["trigger"] for r in records)),
                    "rejection_reasons": dict(Counter(reason for r in records for reason in r["reasons"])),
                    "records_sha256": checksum(out / "records.jsonl")}
        _write_json(out / "manifest.json", manifest)
        if not root.exists():
            out.rename(root)
    return load_ocr_cache(cache_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    prepare_ocr_cache(args.raw_dir, args.cache_dir, args.workers)
    print((args.cache_dir / CACHE_VERSION / "manifest.json").read_text(encoding="utf-8"))
