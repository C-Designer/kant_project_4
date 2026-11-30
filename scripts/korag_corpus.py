"""행정 PDF를 중복 없이 색인하고 출처가 있는 전체 페이지 코퍼스를 만든다."""

from __future__ import annotations

import hashlib
import json
import shutil
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
import pymupdf

from scripts.korag_pdf import extract_page


def normalize_name(name: str) -> str:
    return unicodedata.normalize("NFC", name.strip())


def _write_row(file, row: dict) -> None:
    file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _stage_sources(source_paths: tuple[Path, ...], work: Path) -> dict[str, list[dict]]:
    """동일 바이트를 한 번만 풀고, 모든 원본 행의 위치를 기록한다."""
    origins = defaultdict(list)
    for path in sorted(source_paths):
        split = path.name.split("-", 1)[0]
        parquet = pq.ParquetFile(path)
        # 행정 데이터가 없는 row group의 대형 PDF 열을 읽지 않는다.
        offset = 0
        for index in range(parquet.num_row_groups):
            group = parquet.read_row_group(index, columns=["category", "name"])
            names = group["name"].to_pylist()
            selected = [c == "administration" for c in group["category"].to_pylist()]
            if any(selected):
                row = 0
                for batch in parquet.iter_batches(
                    batch_size=1, row_groups=[index], columns=["content"], use_threads=False,
                ):
                    if selected[row]:
                        blob = batch.column(0)[0].as_buffer()
                        digest = hashlib.sha256(blob).hexdigest()
                        if digest not in origins:
                            (work / f"{digest}.pdf").write_bytes(blob)
                        origins[digest].append({
                            "split": split, "name": normalize_name(names[row]),
                            "raw_name": names[row], "shard": path.name, "row": offset + row,
                        })
                    row += 1
            offset += group.num_rows
    if not origins:
        raise ValueError("No administration PDFs found in the supplied source shards")
    return origins


def _document_ids(origins: dict) -> dict[str, str]:
    by_name = defaultdict(set)
    for digest, records in origins.items():
        for record in records:
            by_name[record["name"]].add(digest)
    ids = {}
    for digest, records in origins.items():
        names = sorted({r["name"] for r in records if r["name"]})
        ids[digest] = next((n for n in names if len(by_name[n]) == 1), f"sha256:{digest}")
    return ids


def _pdf_size(path: Path) -> tuple[int, str | None]:
    try:
        with pymupdf.open(path) as pdf:
            if pdf.needs_pass:
                return 0, "encrypted_pdf"
            if not pdf.page_count:
                return 0, "empty_pdf"
            return pdf.page_count, None
    except (RuntimeError, ValueError):
        return 0, "invalid_pdf"


def stage_pdf_catalog(source_paths: tuple[Path, ...], work: Path) -> list[dict]:
    """원본을 해시별로 한 번만 풀고 추출 방식 간에 공유할 출처 목록을 만든다."""
    origins = _stage_sources(source_paths, work)
    ids = _document_ids(origins)
    documents = []
    for digest in sorted(origins, key=ids.get):
        page_count, error = _pdf_size(work / f"{digest}.pdf")
        doc = {"doc_id": ids[digest], "pdf_sha256": digest, "page_count": page_count}
        if error:
            doc["error"] = error
        documents.append({**doc, "origins": origins[digest]})
    return documents


def source_lookup(documents: list[dict]) -> dict:
    lookup = {}
    for doc in documents:
        for origin in doc["origins"]:
            key = (origin["split"], origin["name"])
            if key in lookup and lookup[key].get("pdf_sha256") != doc["pdf_sha256"]:
                lookup[key] = {"error": "ambiguous_source"}
            else:
                lookup[key] = {k: v for k, v in doc.items() if k != "origins"}
    return lookup


def _extract_range(task):
    work, digest, doc_id, start, stop, wanted = task
    batch_path = work / f"{digest}.{start}.jsonl"
    evidence = {}
    counts = Counter()
    with pymupdf.open(work / f"{digest}.pdf") as pdf, batch_path.open("w", encoding="utf-8") as out:
        for page in range(start, stop):
            try:
                content = extract_page(pdf[page - 1])
            except (RuntimeError, ValueError, IndexError) as exc:
                content = {"text": "", "tables": [], "flags": ["empty_text", f"page_error_{type(exc).__name__}"]}
            page_id = f"{digest}:p{page}"
            row = {"doc_id": doc_id, "page": page, "page_id": page_id, **content}
            _write_row(out, row)
            counts["pages"] += 1
            counts["tables"] += len(content["tables"])
            counts["pages_with_tables"] += bool(content["tables"])
            counts.update({f"page_flag_{flag}": 1 for flag in content["flags"]})
            if page in wanted:
                evidence[doc_id, page] = {
                    "page_id": page_id, "text": content["text"], "flags": content["flags"],
                    "table_count": len(content["tables"]),
                }
    return counts, evidence


def build_corpus(
    raw_dir: Path, output_dir: Path, wanted_pages: dict[tuple[str, str], set[int]], workers: int,
    *, source_paths: tuple[Path, ...] | None = None,
) -> dict:
    """전체 행정 문서와 페이지를 JSONL로 쓰고 1부터 세는 지정 페이지의 조회표를 돌려준다.

    sources[(원본 분할, 정규화한 파일명)]로 문서를 조회한다. 같은 분할 안에서
    파일명 하나가 여러 PDF 바이트열을 가리키면 error가 ambiguous_source다.
    evidence[(doc_id, page)]에는 지정 페이지의 본문, 검토 사유와 페이지 ID가 있다.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temporary:
        work = Path(temporary)
        if source_paths is None:
            source_paths = tuple((raw_dir / "sources").glob("*.parquet"))
        documents = stage_pdf_catalog(source_paths, work)
        lookup = source_lookup(documents)
        counts = Counter(
            source_rows=sum(len(d["origins"]) for d in documents), unique_pdfs=len(documents),
            ambiguous_sources=sum(v.get("error") == "ambiguous_source" for v in lookup.values()),
        )
        tasks = []
        with (work / "documents.jsonl").open("w", encoding="utf-8") as docs:
            for doc in documents:
                _write_row(docs, doc)
                digest, doc_id, page_count = doc["pdf_sha256"], doc["doc_id"], doc["page_count"]
                counts["raw_pages_including_duplicate_pdfs"] += page_count * len(doc["origins"])
                if doc.get("error"):
                    counts[doc["error"]] += 1
                wanted = set()
                for record in doc["origins"]:
                    key = (record["split"], record["name"])
                    if lookup[key].get("doc_id") == doc_id:
                        wanted.update(wanted_pages.get(key, ()))
                # 긴 편람 한 권도 여러 프로세스가 처리할 수 있도록 구간을 나눈다.
                for start in range(1, page_count + 1, 32):
                    stop = min(start + 32, page_count + 1)
                    tasks.append((work, digest, doc_id, start, stop, wanted.intersection(range(start, stop))))

        evidence = {}
        pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
        with pool if pool else nullcontext():
            results = pool.map(_extract_range, tasks) if pool else map(_extract_range, tasks)
            for page_counts, selected in results:
                counts.update(page_counts)
                evidence.update(selected)
        # 실행 순서와 관계없이 문서·페이지 순으로 기록한다.
        with (work / "pages.jsonl").open("wb") as out:
            for _, digest, _, start, _, _ in tasks:
                with (work / f"{digest}.{start}.jsonl").open("rb") as chunk:
                    shutil.copyfileobj(chunk, out)
        for filename in ("documents.jsonl", "pages.jsonl"):
            (work / filename).replace(output_dir / filename)
    return {"sources": lookup, "evidence": evidence, "counts": dict(counts)}
