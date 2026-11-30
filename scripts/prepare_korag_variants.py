"""동일한 KoRAG 행정 원본으로 A–E 방식을 병렬 실행하고 문항별 근거를 검증한다."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

from scripts.download_korag_admin import DEFAULT_RAW, FILES, REVISION, checksum
from scripts.korag_corpus import source_lookup, stage_pdf_catalog
from scripts.korag_hybrid import extract_hybrid
from scripts.korag_layout import build_layout_profile, extract_layout
from scripts.korag_ocr import CACHE_VERSION, DEFAULT_CACHE, apply_ocr, load_ocr_cache, prepare_ocr_cache
from scripts.korag_pdf import native_page
from scripts.korag_tables import extract_structured
from scripts.prepare_korag_admin import (
    DEFAULT_OUTPUT, SPLITS, digest_text, finish, jsonl, read_qa, requested_pages, write_jsonl,
)

METHODS = "ABCDE"
DEFAULT_VARIANTS = DEFAULT_OUTPUT.with_name("korag_admin_variants")
# 고정 PDF의 실물 표본 검수. OCR 엔진의 원시 판정은 캐시에 그대로 보관한다.
OCR_REVIEW = {
    "63b7266e15b68b0bf2d93cc8f7aa7a89cacee0bbc03b9acf291ea095dcf6c99e:p4":
        "대한민국 정책브리핑 표기가 대학민국으로 인식됐고 통합 전후 도식의 표제가 잘못 읽혔다.",
}


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_row(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


@lru_cache(maxsize=1)
def ocr_records(cache_dir):
    return load_ocr_cache(cache_dir)


def shard(work, method, digest):
    return work / method / f"{digest}.jsonl"


def d_page(page, key, cache_dir):
    base = native_page(page)
    record = ocr_records(cache_dir).get(key)
    visual_rejection = key in OCR_REVIEW and record is not None and record["accepted"]
    if visual_rejection:
        record = dict(record, accepted=False, reasons=[*record["reasons"], "visual_review_failed"])
    value = apply_ocr(base, record)
    accepted = bool(record and record["accepted"])
    value.update(ocr_selected=record is not None, ocr_accepted=accepted)
    value["ocr_reasons"] = record["reasons"] if record else []
    value["route"] = "D" if accepted else "A"
    if record:
        value["ocr"]["lines"] = record["lines"]
    if visual_rejection:
        value["ocr"]["visual_review"] = OCR_REVIEW[key]
        value["ocr"]["automatically_accepted"] = True
    return value


def run_document(work, cache_dir, doc, method):
    digest = doc["pdf_sha256"]
    path = shard(work, method, digest)
    with pymupdf.open(work / f"{digest}.pdf") as pdf, path.open("w", encoding="utf-8") as out:
        profile = build_layout_profile(pdf) if method in ("B", "E") else None
        if method == "E":
            inputs = [jsonl(shard(work, v, digest)) for v in "ABCD"]
            for page, parts in zip(pdf, zip(*inputs, strict=True), strict=True):
                if any(p["page"] != page.number + 1 for p in parts):
                    raise ValueError(f"Mismatched hybrid input: {digest} page {page.number+1}")
                result = extract_hybrid(page, profile, *parts)
                if parts[3]["ocr_selected"] and "ocr" not in result:
                    result["ocr"] = parts[3]["ocr"]
                write_row(out, dict(result, page=page.number + 1))
            return
        for page in pdf:
            if method == "A":
                result = native_page(page)
            elif method == "B":
                result = extract_layout(page, profile)
            elif method == "C":
                result = extract_structured(page)
                if not result["tables"] and result["structure_valid"]:
                    # 단순 텍스트 쪽에서는 A와 같은 읽기 순서를 쓴다.
                    result.update(native_page(page), route="A")
            elif method == "D":
                result = d_page(page, f"{digest}:p{page.number + 1}", cache_dir)
            else:
                raise ValueError(method)
            write_row(out, dict(result, page=page.number + 1, route=result.get("route", method)))


def extract_parallel(work, docs, cache_dir, workers):
    for method in METHODS:
        (work / method).mkdir()
    # A~D는 서로 독립적이다. 한 PDF의 네 결과가 모이면 그 PDF의 E를 바로 예약한다.
    jobs = deque((doc, method) for doc in sorted(docs, key=lambda d: -d["page_count"]) for method in "ABCD")
    pending = {}
    done_per_pdf = Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while jobs or pending:
            while jobs and len(pending) < workers:
                doc, method = jobs.popleft()
                job = pool.submit(run_document, work, cache_dir, doc, method)
                pending[job] = (doc, method)
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for job in completed:
                doc, method = pending.pop(job)
                job.result()
                if method != "E":
                    digest = doc["pdf_sha256"]
                    done_per_pdf[digest] += 1
                    if done_per_pdf[digest] == 4:
                        jobs.appendleft((doc, "E"))


def assemble(method, work, out, docs, sources, wanted, qa, raw_dir, ocr_manifest):
    out.mkdir()
    write_jsonl(out / "documents.jsonl", docs)
    evidence = {}
    routes, fallback, selection = Counter(), Counter(), Counter()
    counts = Counter(
        source_rows=sum(len(d["origins"]) for d in docs), unique_pdfs=len(docs),
        raw_pages_including_duplicate_pdfs=sum(d["page_count"] * len(d["origins"]) for d in docs),
        ambiguous_sources=sum(s.get("error") == "ambiguous_source" for s in sources.values()),
    )
    with (out / "pages.jsonl").open("w", encoding="utf-8") as pages, (out / "page_methods.jsonl").open("w", encoding="utf-8") as traces:
        for doc in docs:
            doc_id, digest = doc["doc_id"], doc["pdf_sha256"]
            for row in jsonl(shard(work, method, digest)):
                number = row.pop("page")
                key = f"{digest}:p{number}"
                text, tables, flags = (row.pop(field) for field in ("text", "tables", "flags"))
                page = dict(doc_id=doc_id, page=number, page_id=key, text=text, tables=tables, flags=flags)
                write_row(pages, page)
                # 표 원문은 pages에 있으므로 중간 교체 문자열은 별도로 복제하지 않는다.
                row.pop("table_regions", None)
                write_row(traces, dict(page_id=key, doc_id=doc_id, page=number, **row))
                routes[row["route"]] += 1
                fallback.update(row.get("fallback_reasons", []))
                counts["pages"] += 1
                counts["tables"] += len(tables)
                counts["pages_with_tables"] += bool(tables)
                counts["validated_tables"] += sum(t.get("validated", False) for t in tables)
                counts["separated_margin_lines"] += len(row.get("layout", {}).get("separated", []))
                counts.update("page_flag_" + f for f in flags)
                if method == "D" and row.get("ocr_selected"):
                    selection["attempted"] += 1
                    selection["accepted" if row["ocr_accepted"] else "rejected"] += 1
                    if "visual_review_failed" in row["ocr_reasons"]:
                        selection["visually_rejected_after_auto_acceptance"] += 1
                if number in wanted[doc_id]:
                    evidence[doc_id, number] = dict(page_id=key, text=text, flags=flags, table_count=(
                        sum(t.get("validated", False) for t in tables)
                    ))
    corpus = {"sources": sources, "counts": dict(counts), "evidence": evidence}
    report = finish(raw_dir, out, qa, corpus)
    report.update(method=method, page_routes=dict(routes), fallback_reasons=dict(fallback))
    if method == "D":
        report["ocr_selection"] = dict(selection)
        if (
            selection["attempted"] != ocr_manifest["selected_pages"]
            or selection["accepted"] + selection["visually_rejected_after_auto_acceptance"] != ocr_manifest["accepted_pages"]
            or counts["pages"] != ocr_manifest["scanned_pages"]
        ):
            raise ValueError("OCR cache and reconstructed source corpus differ")
    if method in ("D", "E"):
        report["ocr_manifest"] = ocr_manifest
    save_json(out / "report.json", report)
    return report


def compare(out, reports):
    baseline = {p["page_id"]: digest_text(p["text"]) for p in jsonl(out / "A/pages.jsonl")}
    branch_hashes = {
        m: {p["page_id"]: digest_text(p["text"]) for p in jsonl(out / m / "pages.jsonl")} for m in ("B", "D")
    }
    candidate_sets = {
        m: {s: {r["question_id"] for r in jsonl(out / m / f"{s}_candidates.jsonl")} for s in SPLITS}
        for m in METHODS
    }
    summary = {}
    for m, report in reports.items():
        ids = set()
        changed = 0
        for p, trace in zip(jsonl(out / m / "pages.jsonl"), jsonl(out / m / "page_methods.jsonl"), strict=True):
            key = p["page_id"]
            if trace["page_id"] != key or key in ids:
                raise ValueError(f"{m}: inconsistent page trace: {key}")
            ids.add(key)
            digest = digest_text(p["text"])
            changed += digest != baseline[key]
            route = trace["route"]
            if route == "A" and digest != baseline[key]:
                raise ValueError(f"{m}: A fallback text mismatch: {key}")
            if m == "E":
                if route in branch_hashes and digest != branch_hashes[route][key]:
                    raise ValueError(f"E: {route} branch text mismatch: {key}")
                if route == "B+C" and (not p["tables"] or not all(t["validated"] for t in p["tables"])):
                    raise ValueError(f"E: invalid mixed-page tables: {key}")
                if route == "A" and not trace["fallback_reasons"]:
                    raise ValueError(f"E: missing fallback reason: {key}")
        if ids != baseline.keys():
            raise ValueError(f"{m}: source page inventory mismatch")
        by_split = {}
        for split in SPLITS:
            keep, base = candidate_sets[m][split], candidate_sets["A"][split]
            by_split[split] = {"candidates": len(keep), "added_vs_A": sorted(keep - base), "removed_vs_A": sorted(base - keep)}
        summary[m] = {
            "pages": len(ids), "pages_with_different_text_from_A": changed,
            "source_pdf_count": report["corpus"]["unique_pdfs"], "page_routes": report["page_routes"],
            "detected_tables": report["corpus"]["tables"], "validated_tables": report["corpus"]["validated_tables"],
            "separated_margin_lines": report["corpus"]["separated_margin_lines"],
            "ocr_selection": report.get("ocr_selection", {}), "fallback_reasons": report["fallback_reasons"],
            "qa": by_split, "verification": report["verification"],
        }
    return {
        "revision": REVISION, "methods": summary, "common_candidates": {
            s: sorted(set.intersection(*(sets[s] for sets in candidate_sets.values()))) for s in SPLITS
        },
    }


def publish_all(staged, output):
    if not output.exists():
        staged.rename(output)
        return
    def hashes(path):
        return {p.relative_to(path): checksum(p) for p in path.rglob("*") if p.is_file()}
    if hashes(staged) != hashes(output):
        raise FileExistsError(f"기존 결과와 다릅니다. --output-dir로 새 경로를 지정하세요: {output}")


def run(raw_dir, output, cache_dir, workers):
    if workers < 1:
        raise ValueError("--workers must be positive")
    for name, expected in FILES.items():
        if checksum(raw_dir / name) != expected:
            raise ValueError(f"원본의 SHA-256이 다릅니다: {name}")
    prepare_ocr_cache(raw_dir=raw_dir, cache_dir=cache_dir)
    ocr_manifest = json.loads((cache_dir / CACHE_VERSION / "manifest.json").read_text(encoding="utf-8"))
    qa = read_qa(raw_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        work = Path(temporary)
        staged = work / "result"
        staged.mkdir()
        source_paths = tuple(raw_dir / f for f in FILES if f.startswith("sources/"))
        docs = stage_pdf_catalog(source_paths, work)
        sources = source_lookup(docs)
        wanted = defaultdict(set)
        for name, pages in requested_pages(qa).items():
            if name in sources and not sources[name].get("error"):
                wanted[sources[name]["doc_id"]].update(pages)
        extract_parallel(work, docs, cache_dir, workers)
        reports = {m: assemble(m, work, staged / m, docs, sources, wanted, qa, raw_dir, ocr_manifest) for m in METHODS}
        comparison = compare(staged, reports)
        save_json(staged / "comparison.json", comparison)
        publish_all(staged, output)
    for method, stats in comparison["methods"].items():
        print(method, {s: stats["qa"][s]["candidates"] for s in SPLITS}, stats["page_routes"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_VARIANTS)
    parser.add_argument("--ocr-cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    run(args.raw_dir, args.output_dir, args.ocr_cache, args.workers)


if __name__ == "__main__":
    main()
