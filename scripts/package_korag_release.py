"""공개 판정 문서와 허용 페이지의 A~E 결과만 재현 가능한 ZIP으로 묶는다."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts.download_korag_admin import REVISION

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ROOT / "data/processed/korag_admin_variants"
REVIEW = ROOT / "data/korag-admin-rights.jsonl"
METHODS = {"A": "basic", "B": "layout", "C": "tables", "D": "ocr", "E": "hybrid"}
TERMS = {n: f"https://www.kogl.or.kr/info/licenseType{n}.do" for n in (1, 2)}
INDEX_FIELDS = ("question_id", "upstream_id", "upstream_split", "upstream_shard", "upstream_row",
                "doc_id", "pages", "page_ids", "context_sha256")
PHONE = re.compile(r"(?<!\d)\(?0\s*[1-9](?:\s*\d){0,2}[\s.\-)]*\d(?:\s*\d){1,3}[\s.\-]+\d(?:\s*\d){3}(?!\d)")
PRIVATE_ID = re.compile(r"(?<!\d)\d{6}\s*-\s*[1-8]\d{6}(?!\d)")
EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+\s*@\s*[A-Za-z0-9.\-]+\s*\.\s*[A-Za-z]{2,}")
CONTACT_LABELS = ("담당자", "책임자", "담당과장", "담당사무관", "담당부서", "담당공무원연락처",
                  "휴대전화", "핸드폰", "주민등록번호", "수상자명단", "개인정보수집동의")


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def encode_jsonl(values):
    return "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in values).encode()


def validate_review(documents, reviews):
    docs = {d["pdf_sha256"]: d for d in documents}
    if len(reviews) != len(docs) or {r["pdf_sha256"] for r in reviews} != docs.keys():
        raise ValueError("권리 검토 목록이 고유 PDF 목록과 일치하지 않습니다.")
    for r in reviews:
        d = docs[r["pdf_sha256"]]
        if r["doc_id"] != d["doc_id"] or r["status"] not in ("allow", "hold"):
            raise ValueError(f"잘못된 문서 판정: {r['doc_id']}")
        if r["status"] == "hold":
            continue
        if r["kogl_type"] not in TERMS or not all(r[k] for k in ("publisher", "year", "author", "source_url", "evidence")):
            raise ValueError(f"이용조건 또는 출처 누락: {r['doc_id']}")
        if not r["source_url"].startswith("https://"):
            raise ValueError(f"공식 출처 URL 확인 필요: {r['doc_id']}")
        if any(not isinstance(n, int) or not 1 <= n <= d["page_count"] for n in r["excluded_pages"]):
            raise ValueError(f"페이지 범위 오류: {r['doc_id']}")


def private_contact(page):
    fields = [page["text"]]
    for table in page["tables"]:
        fields.extend(cell for row in table["rows"] for cell in row if cell)
    text = unicodedata.normalize("NFKC", "\n".join(fields))
    for dash in ("–", "—", "‐", "‑", "−", "－"):
        text = text.replace(dash, "-")
    compact = "".join(text.split())
    return (any(word in compact for word in CONTACT_LABELS)
            or PHONE.search(text) or EMAIL.search(text) or PRIVATE_ID.search(text))


def page_selection(variants, reviews, documents):
    rows = {r["doc_id"]: r for r in reviews if r["status"] == "allow"}
    withheld = defaultdict(set)
    reference = {(doc["doc_id"], p): f"{doc['pdf_sha256']}:p{p}" for doc in documents
                 for p in range(1, doc["page_count"] + 1)}
    for key in METHODS:
        seen = set()
        for p in read_rows(variants / key / "pages.jsonl"):
            ident = (p["doc_id"], p["page"])
            if p["page_id"] != reference[ident] or ident in seen:
                raise ValueError(f"페이지 연결 오류: {key} {ident}")
            seen.add(ident)
            if p["doc_id"] in rows and private_contact(p):
                withheld[p["doc_id"]].add(p["page"])
        if seen != reference.keys():
            raise ValueError(f"누락된 페이지: {key}")
    public = {
        ident: pid for ident, pid in reference.items()
        if ident[0] in rows and ident[1] not in rows[ident[0]]["excluded_pages"]
        and ident[1] not in withheld[ident[0]]
    }
    if not public:
        raise ValueError("공개 가능한 페이지가 없습니다.")
    return public, withheld


def metadata(docs, reviews, public, withheld):
    included = defaultdict(list)
    for name, page in public:
        included[name].append(page)
    catalog = {d["doc_id"]: d for d in docs}
    rows = []
    for r in reviews:
        name = r["doc_id"]
        if name not in included:
            continue
        item = {k: r[k] for k in ("doc_id", "pdf_sha256", "kogl_type", "publisher", "year", "author", "source_url", "evidence")}
        item.update(
            title=r.get("title") or name, terms_url=TERMS[r["kogl_type"]],
            original_page_count=catalog[name]["page_count"], included_pages=sorted(included[name]),
            rights_review_excluded_pages=r["excluded_pages"], contact_screen_pages=sorted(withheld[name]),
        )
        rows.append(item)
    return rows


def add_file(archive, name, data):
    member = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    member.compress_type = ZIP_DEFLATED
    member.create_system = 3
    member.external_attr = 0o100644 << 16
    archive.writestr(member, data)


def attribution(rows):
    lines = ["# 원문 출처와 이용조건", "", "각 원문은 아래 기관에서 공공누리로 개방했습니다. 이 정제본은 해당 원문의 페이지에서 추출한 텍스트와 표입니다.", ""]
    for r in rows:
        title = r["title"].replace("[", "\\[").replace("]", "\\]")
        lines.append(f'- {r["year"]}년 {r["publisher"]}, 「{title}」. 작성 {r["author"]}. '
                     f'[공식 원문](<{r["source_url"]}>) · [공공누리 제{r["kogl_type"]}유형]({r["terms_url"]})')
    return ("\n".join(lines) + "\n").encode()


def projected_pages(rows, public):
    pages = []
    for row in rows:
        ident = row["doc_id"], row["page"]
        if ident not in public:
            continue
        # 공개 대상은 정제 본문과 셀 문자열이다. 원본 PDF, 그림, 비채택 OCR은 포함 대상에서 제외한다.
        tables = [{k: table[k] for k in ("bbox", "rows", "validated", "review") if k in table}
                  for table in row["tables"]]
        pages.append({k: row[k] for k in ("doc_id", "page", "page_id", "text", "flags")} | {"tables": tables})
    return pages


def qa_index(method_dir, split, text_by_id):
    index = []
    for row in read_rows(method_dir / f"{split}_candidates.jsonl"):
        if any(pid not in text_by_id for pid in row["page_ids"]):
            continue
        context = "\n\n".join(text_by_id[pid] for pid in row["page_ids"])
        if sha256(context.encode()).hexdigest() != row["context_sha256"]:
            raise ValueError(f"공개 지문 해시 불일치: {row['question_id']}")
        index.append({k: row[k] for k in INDEX_FIELDS})
    return index


def build_zip(variants, method, rights, public, dest):
    directory = variants / method
    pages = projected_pages(read_rows(directory / "pages.jsonl"), public)
    texts = {p["page_id"]: p["text"] for p in pages}
    if set(texts) != set(public.values()):
        raise ValueError("공개 결정 페이지와 결과가 다릅니다.")
    routes = [
        {k: r[k] for k in ("page_id", "route", "fallback_reasons") if k in r}
        for r in read_rows(directory / "page_methods.jsonl") if r["page_id"] in texts
    ]
    if {r["page_id"] for r in routes} != texts.keys() or len(routes) != len(texts):
        raise ValueError("처리 경로가 없는 공개 페이지가 있습니다.")
    index = {s: qa_index(directory, s, texts) for s in ("train", "validation")}
    summary = dict(method=method, source="LDCC/korag", revision=REVISION, documents=len(rights),
                   pages=len(pages), routes=dict(Counter(r["route"] for r in routes)),
                   qa_reference_counts={s: len(rows) for s, rows in index.items()},
                   documents_by_kogl_type=dict(Counter(r["kogl_type"] for r in rights)))
    note = f"""# KoRAG 행정 공개 정제본 {method} ({METHODS[method]})

정제한 페이지 {len(pages)}쪽, 출처 문서 {len(rights)}개를 담았습니다. 원본 문서별 작성기관·저작자, 작성연도, 제목, 원문 링크와 공공누리 유형은 [출처 목록](ATTRIBUTION.md)에 있습니다. documents.jsonl에는 판정 근거와 공개 페이지 번호도 있습니다. 자료를 인용하거나 재배포할 때 해당 문서의 출처와 이용조건을 함께 표시하세요.

- 공공누리 제1유형은 출처표시 조건으로 변경·재배포할 수 있습니다. https://www.kogl.or.kr/info/licenseType1.do
- 공공누리 제2유형 자료의 변경·재배포는 출처표시와 비상업적 이용 조건을 따릅니다. https://www.kogl.or.kr/info/licenseType2.do
- 이 배포는 교육 프로젝트의 비영리 배포입니다. 각 문서의 원래 조건이 적용됩니다. 원 제공기관과 KoRAG 제작진은 이 정제본의 제작에 참여하거나 결과를 인증한 바 없습니다.

pages.jsonl의 text 및 tables는 원본 PDF를 기계적으로 추출·가공한 결과입니다. A는 기본 추출, B는 문단 좌표와 반복 여백 정리, C는 표 구조화, D는 선택적 OCR, E는 검증 결과에 따라 방식을 조합합니다. 숫자, 단위, 원문 읽기 방향은 공식 자료와 대조하세요. contact_screen_pages와 rights_review_excluded_pages는 원문에서 제외한 쪽입니다. page_methods.jsonl에는 실제 적용 방식을 기록했습니다.

train_index.jsonl과 validation_index.jsonl은 공개 페이지로 지문을 전부 재구성할 수 있는 문항의 위치만 담습니다. 질문·증강 질문·참고답변의 별도 재배포 허락을 확인하지 못하여 원문 문답 문자열은 제외했습니다. 동일 리비전의 KoRAG에서 upstream_shard의 upstream_row(0부터 시작)를 읽고 upstream_id를 확인하면 원본 문항을 연결할 수 있습니다. 지문은 page_ids 순서대로 본문을 빈 줄 하나로 이어 붙인 UTF-8 문자열이며 context_sha256으로 대조할 수 있습니다.

데이터 제공: LDCC (롯데이노베이트). https://huggingface.co/datasets/LDCC/korag/tree/{REVISION}
"""
    name = f"{method}-{METHODS[method]}.zip"
    with ZipFile(dest / name, "w") as archive:
        add_file(archive, "README.md", note.encode())
        add_file(archive, "ATTRIBUTION.md", attribution(rights))
        add_file(archive, "documents.jsonl", encode_jsonl(rights))
        add_file(archive, "pages.jsonl", encode_jsonl(pages))
        add_file(archive, "page_methods.jsonl", encode_jsonl(routes))
        for split in index:
            add_file(archive, f"{split}_index.jsonl", encode_jsonl(index[split]))
        add_file(archive, "report.json", (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode())
    return summary


def build(variants, review_path, dest):
    comparison = json.loads((variants / "comparison.json").read_text(encoding="utf-8"))
    if comparison["revision"] != REVISION or set(comparison["methods"]) != set(METHODS):
        raise ValueError("권리 검토에 사용한 KoRAG 리비전과 방식 목록을 확인하세요.")
    docs = read_rows(variants / "A/documents.jsonl")
    reviews = read_rows(review_path)
    validate_review(docs, reviews)
    public, withheld = page_selection(variants, reviews, docs)
    rights = metadata(docs, reviews, public, withheld)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "release"
        folder.mkdir()
        summaries = [build_zip(variants, k, rights, public, folder) for k in METHODS]
        sums = [f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(folder.glob("*.zip"))]
        (folder / "SHA256SUMS").write_text("".join(sums), encoding="utf-8")
        if dest.exists():
            same_names = {p.name for p in dest.iterdir()} == {p.name for p in folder.iterdir()}
            if not same_names or any(not (dest / p.name).is_file() or (dest / p.name).read_bytes() != p.read_bytes()
                                     for p in folder.iterdir()):
                raise FileExistsError(f"기존 결과와 다릅니다. 새 출력 디렉터리를 지정하세요: {dest}")
        else:
            folder.rename(dest)
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", type=Path, default=VARIANTS)
    parser.add_argument("--review", type=Path, default=REVIEW)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/korag_admin_release")
    args = parser.parse_args()
    print(json.dumps(build(args.variants, args.review, args.output_dir), ensure_ascii=False, indent=2))
