"""KoRAG 행정 PDF 전체와 원문 근거가 연결된 학습·평가 후보를 생성한다.

    uv run --group data-prep python -m scripts.prepare_korag_admin
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from scripts.download_korag_admin import DEFAULT_RAW, FILES, REVISION, TOKENIZER_REVISION, checksum
from scripts.korag_corpus import build_corpus, normalize_name
from scripts.korag_pdf import clean_text

MAX_TOKENS = 2500
MIN_OVERLAP = 0.60
EVAL_DOC_CAP = 10
# 원본 표와 질문을 직접 대조한 판정. 근거와 대상 리비전은 data/korag-admin.md에 기록한다.
REVIEWED_EXCLUSIONS = {"train:3970": "ambiguous_response_group"}
SPLITS = ("train", "validation")
DEFAULT_OUTPUT = DEFAULT_RAW.parents[1] / "processed/korag_admin"
# 천 단위 구분 기호는 비교할 때만 지운다. 날짜의 하이픈과 음수 부호는 단위까지
# 검증해야 하므로 이 지표는 숫자 문자열의 존재를 점검하는 보조 지표로 쓴다.
NUMBER = re.compile(r"[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?")


def jsonl(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def digest_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def answer_coverage(answer, context):
    """공백 제외 답변 고유 bigram을 분모로 한 재현율."""
    text = "".join(answer.split())
    reference = "".join(context.split())
    if len(text) < 2:
        return float(bool(text) and text in reference)
    grams = set(zip(text, text[1:]))
    return len(grams.intersection(zip(reference, reference[1:]))) / len(grams)


def numbers(text):
    return {n.replace(",", "") for n in NUMBER.findall(text)}


def read_qa(raw_dir):
    rows = []
    for name in FILES:
        if not name.startswith("qa/"):
            continue
        split = Path(name).name.split("-", 1)[0]
        for index, row in enumerate(pq.read_table(raw_dir / name).to_pylist()):
            if row["category"] == "administration":
                rows.append(dict(row, upstream_split=split, upstream_shard=name, upstream_row=index))
    ids = Counter((r["upstream_split"], r["id"]) for r in rows)
    for row in rows:
        key = row["upstream_split"], row["id"]
        # 고정 리비전에서 중복되는 ID도 원본 Parquet 행까지 되짚을 수 있다.
        suffix = f":row-{row['upstream_row']}" if ids[key] > 1 else ""
        row["question_id"] = f"{key[0]}:{key[1]}{suffix}"
    return rows


def requested_pages(qa):
    wanted = defaultdict(set)
    for row in qa:
        wanted[row["upstream_split"], normalize_name(row["source"])].update(row["pages"] or [])
    return wanted


def link_question(row, corpus, tokenizer):
    split = row["upstream_split"]
    source = normalize_name(row["source"])
    pages = row["pages"]
    record = {
        "question_id": row["question_id"], "upstream_id": row["id"], "upstream_split": split,
        "upstream_shard": row["upstream_shard"], "upstream_row": row["upstream_row"],
        "source": source, "raw_source": row["source"], "pages": pages,
    }
    question = clean_text(row["question"]["content"] or "")
    answer = clean_text(row["answer"] or "")
    info = corpus["sources"].get((split, source))
    if info is None or info.get("error"):
        return record, [(info or {}).get("error", "missing_pdf")]
    doc_id = record["doc_id"] = info["doc_id"]
    if not pages or any(p < 1 or p > info["page_count"] for p in pages):
        return record, ["out_of_range_page"]
    evidence = [corpus["evidence"][doc_id, p] for p in pages]
    flags = sorted({flag for e in evidence for flag in e["flags"]})
    record["page_flags"] = flags
    reasons = []
    if not question or not answer:
        reasons.append("empty_qa")
    if any(not e["text"] or "unreadable_text" in e["flags"] for e in evidence):
        reasons.append("unusable_page_text")
    if any(flag.startswith("table_extraction_error") for flag in flags):
        reasons.append("table_extraction_error")
    if reasons:
        return record, reasons
    context = "\n\n".join(e["text"] for e in evidence)
    overlap = answer_coverage(answer, context)
    n_tokens = len(tokenizer.encode(context, add_special_tokens=False).ids)
    if n_tokens > MAX_TOKENS:
        reasons.append("long_context")
    if overlap < MIN_OVERLAP:
        reasons.append("low_answer_overlap")
    record.update(
        context_tokens=n_tokens, answer_bigram_coverage=round(overlap, 6),
        context_sha256=digest_text(context),
        answer_numbers_to_review=sorted(numbers(answer) - numbers(context)),
        structured_table_pages=[p for p, e in zip(pages, evidence) if e["table_count"]],
    )
    if not reasons:
        record.update(
            question=question, question_type=row["question"]["type"],
            noised_questions=row["question"]["noised_questions"], answer=answer, context=context,
            page_ids=[e["page_id"] for e in evidence],
        )
    return record, reasons


def make_candidates(qa, corpus, raw_dir, output_dir):
    tokenizer = Tokenizer.from_file(str(raw_dir / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    train_names = {normalize_name(r["source"]) for r in qa if r["upstream_split"] == "train"}
    documents = list(jsonl(output_dir / "documents.jsonl"))
    train_docs = {
        d["doc_id"] for d in documents
        if any(o["split"] == "train" and o["name"] in train_names for o in d["origins"])
    }
    train_source_only = {
        d["doc_id"] for d in documents if any(o["split"] == "train" for o in d["origins"])
    } - train_docs
    candidates = {s: [] for s in SPLITS}
    excluded = []
    per_doc = Counter()
    train_contexts = set()
    overlap_sources = Counter()
    through_quality = Counter()
    quality_shared = 0
    for raw in sorted(qa, key=lambda r: (SPLITS.index(r["upstream_split"]), r["question_id"])):
        row, reasons = link_question(raw, corpus, tokenizer)
        split = row["upstream_split"]
        if not reasons:
            through_quality[split] += 1
        if row["question_id"] in REVIEWED_EXCLUSIONS:
            reasons.append(REVIEWED_EXCLUSIONS[row["question_id"]])
        if split == "validation":
            if row["source"] in train_names or row.get("doc_id") in train_docs:
                overlap_sources[row["source"]] += 1
                quality_shared += int(not reasons)
                reasons.append("train_document_overlap")
            elif row.get("context_sha256") in train_contexts:
                reasons.append("train_context_overlap")
            if not reasons and per_doc[row["doc_id"]] >= EVAL_DOC_CAP:
                reasons.append("evaluation_doc_cap")
        if reasons:
            # 보류 목록은 재검토에 필요한 원본 행과 지표만 담는다.
            for field in ("question", "question_type", "noised_questions", "answer", "context", "page_ids"):
                row.pop(field, None)
            excluded.append(dict(row, reasons=reasons))
            continue
        candidates[split].append(row)
        if split == "train":
            train_contexts.add(row["context_sha256"])
        else:
            per_doc[row["doc_id"]] += 1
    for split, rows in candidates.items():
        write_jsonl(output_dir / f"{split}_candidates.jsonl", rows)
    write_jsonl(output_dir / "excluded.jsonl", excluded)
    summary = {}
    for split, accepted in candidates.items():
        raw = [r for r in qa if r["upstream_split"] == split]
        rejected = [r for r in excluded if r["upstream_split"] == split]
        summary[split] = {
            "raw_questions": len(raw), "raw_qa_documents": len({normalize_name(r["source"]) for r in raw}),
            "quality_pass": through_quality[split], "candidates": len(accepted),
            "candidate_documents": len({r["doc_id"] for r in accepted}), "excluded": len(rejected),
            "exclusion_reasons_nonexclusive": dict(Counter(s for r in rejected for s in r["reasons"])),
            "source_names_trimmed_rows": sum(r["source"] != r["source"].strip() for r in raw),
            "repeated_upstream_ids": [i for i, n in Counter(r["id"] for r in raw).items() if n > 1],
            "candidate_questions_with_unmatched_numbers": sum(bool(r["answer_numbers_to_review"]) for r in accepted),
            "candidate_questions_with_tables": sum(bool(r["structured_table_pages"]) for r in accepted),
        }
    return {
        "dataset": "LDCC/korag", "revision": REVISION, "tokenizer_revision": TOKENIZER_REVISION,
        "input_sha256": FILES, "max_context_tokens": MAX_TOKENS, "min_answer_bigram_coverage": MIN_OVERLAP,
        "evaluation_max_per_document": EVAL_DOC_CAP, "corpus": corpus["counts"], "qa": summary,
        "validation_raw_overlap_by_source": dict(overlap_sources), "validation_quality_pass_on_train_documents": quality_shared,
        "validation_candidates_on_train_pdfs_without_train_qa": dict(Counter(
            r["doc_id"] for r in candidates["validation"] if r["doc_id"] in train_source_only
        )),
    }


def verify(output, qa):
    """저장된 산출물을 다시 열어 페이지와 지문, 원본 행까지 대조한다."""
    docs = {r["doc_id"]: r for r in jsonl(output / "documents.jsonl")}
    pages = {}
    for p in jsonl(output / "pages.jsonl"):
        key = (p["doc_id"], p["page"])
        if key in pages or key[0] not in docs or not 1 <= key[1] <= docs[key[0]]["page_count"]:
            raise ValueError(f"Invalid or duplicate corpus page: {key}")
        expected = f"{docs[key[0]]['pdf_sha256']}:p{key[1]}"
        if p["page_id"] != expected or set(p) != {"doc_id", "page", "page_id", "text", "tables", "flags"}:
            raise ValueError(f"Unexpected corpus page ID or fields: {key}")
        pages[key] = (p["page_id"], p["text"])
    if len(pages) != sum(doc["page_count"] for doc in docs.values()):
        raise ValueError("Incomplete corpus")
    raw_by_id = {r["question_id"]: r for r in qa}
    train_names = {normalize_name(r["source"]) for r in qa if r["upstream_split"] == "train"}
    observed = set()
    split_docs, split_contexts = {}, {}
    candidates = {s: list(jsonl(output / f"{s}_candidates.jsonl")) for s in SPLITS}
    excluded = list(jsonl(output / "excluded.jsonl"))
    for row in [*candidates["train"], *candidates["validation"], *excluded]:
        qid = row["question_id"]
        raw = raw_by_id[qid]
        if (
            qid in observed or row["upstream_id"] != raw["id"]
            or any(row[key] != raw[key] for key in ("upstream_split", "upstream_row", "upstream_shard", "pages"))
            or row["raw_source"] != raw["source"] or row["source"] != normalize_name(raw["source"])
        ):
            raise ValueError(f"QA provenance mismatch: {qid}")
        observed.add(qid)
    if len(observed) != len(qa):
        raise ValueError("Input rows missing from candidate and exclusion files")
    for split, rows in candidates.items():
        for r in rows:
            raw = raw_by_id[r["question_id"]]
            evidence = [pages[r["doc_id"], p] for p in r["pages"]]
            context = "\n\n".join(text for _, text in evidence)
            origins = docs[r["doc_id"]]["origins"]
            if not any(o["split"] == split and o["name"] == r["source"] for o in origins):
                raise ValueError(f"Candidate source PDF mismatch: {r['question_id']}")
            if split == "validation" and (
                r["source"] in train_names or any(o["split"] == "train" and o["name"] in train_names for o in origins)
            ):
                raise ValueError(f"Validation evidence used in original train QA: {r['question_id']}")
            if (
                r["upstream_split"] != split or [i for i, _ in evidence] != r["page_ids"]
                or context != r["context"] or digest_text(context) != r["context_sha256"]
                or r["question"] != clean_text(raw["question"]["content"])
                or r["answer"] != clean_text(raw["answer"])
                or r["noised_questions"] != raw["question"]["noised_questions"]
                or r["question_type"] != raw["question"]["type"]
            ):
                raise ValueError(f"Candidate evidence mismatch: {r['question_id']}")
        split_docs[split] = {r["doc_id"] for r in rows}
        split_contexts[split] = {r["context_sha256"] for r in rows}
    if split_docs["train"] & split_docs["validation"] or split_contexts["train"] & split_contexts["validation"]:
        raise ValueError("Train/validation document or passage overlap")
    if any(n > EVAL_DOC_CAP for n in Counter(r["doc_id"] for r in candidates["validation"]).values()):
        raise ValueError("Too many validation questions for one document")
    return {
        "verified_raw_questions": len(observed), "verified_candidate_contexts": sum(map(len, candidates.values())),
        "verified_pages": len(pages), "shared_candidate_documents": 0, "shared_candidate_contexts": 0,
    }


def finish(raw_dir, staged, qa, corpus):
    report = make_candidates(qa, corpus, raw_dir, staged)
    report["verification"] = verify(staged, qa)
    with (staged / "report.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
    return report


def publish(staged, output):
    if output.exists():
        # 동일 실행은 그대로 재사용한다. 다른 결과나 사용자가 둔 파일을 덮어쓰지 않는다.
        if {f.name for f in staged.iterdir()} == {f.name for f in output.iterdir()} and all(
            (output / f.name).is_file() and checksum(output / f.name) == checksum(f) for f in staged.iterdir()
        ):
            return
        raise FileExistsError(f"기존 결과와 다릅니다. --output-dir로 새 경로를 지정하세요: {output}")
    staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    for filename, expected in FILES.items():
        path = args.raw_dir / filename
        if not path.is_file() or checksum(path) != expected:
            parser.error(f"원본 파일을 복구하세요: {filename} (python -m scripts.download_korag_admin)")
    qa = read_qa(args.raw_dir)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as temporary:
        staged = Path(temporary) / "korag_admin"
        source_paths = tuple(args.raw_dir / name for name in FILES if name.startswith("sources/"))
        corpus = build_corpus(args.raw_dir, staged, requested_pages(qa), args.workers, source_paths=source_paths)
        report = finish(args.raw_dir, staged, qa, corpus)
        publish(staged, args.output_dir)
    print(json.dumps(report["qa"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
