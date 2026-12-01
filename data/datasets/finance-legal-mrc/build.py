"""Run with Python 3.12 and pyarrow: python build.py RAW_SUBSET_DIR OUTPUT_DIR."""
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata
from collections import Counter

import pyarrow.parquet as pq

REV = "862644c8087f7a1971801df84cebb1144a422ac7"
URL = f"https://huggingface.co/datasets/shchoice/finance-legal-mrc/tree/{REV}"
TOPICS = {
    "국회": r"국회|국정감사|의정활동|의원발의|상임위원회|교섭단체|의회정치",
    "입법": r"입법|법률안|의원입법|법안심사|법안발의",
    "선거": r"선거|총선거|대통령선거|사전투표|선거관리위원회|선관위|유권자|비례대표|선거구|투표율|대선후보",
    "정당": r"정당정치|정당법|정당제|정당공천|정당민주|정당활동|정당설립|정당해산|지역정당|정당공약|정당명부|정당득표|정당의후보|정당의공천|공천|당원|정치자금법|야당|여당|다당제|양당제",
}
CONTACT = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|(?<!\d)01[016789][- ]?\d{3,4}[- ]?\d{4}(?!\d)|(?<!\d)\d{6}-[1-8]\d{6}(?!\d)")


def clean(text):
    return unicodedata.normalize("NFC", (text or "").replace("\r\n", "\n").replace("\r", "\n")).strip()


def compact(text):
    return "".join(text.split())


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def topics(text):
    text = compact(text)
    return {name for name, expression in TOPICS.items() if re.search(expression, text)}


def encode(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def build(raw, out):
    out.mkdir(parents=True, exist_ok=True)
    docs, qa, counts = {}, [], Counter()
    train_titles, train_contexts, seen = set(), set(), set()
    hashes = {}
    for split in ("train", "test"):
        path = raw / f"{split}-00000-of-00001.parquet"
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = pq.read_table(path).to_pylist()
        assert len(rows) == {"train": 61746, "test": 9124}[split]
        for i, r in enumerate(rows):
            title, body, q, ans = [clean(r[k]) for k in ("doc_title", "context", "question", "answer_text")]
            doc, passage = digest(compact(title)), digest(compact(body))
            if split == "train":
                train_titles.add(doc)
                train_contexts.add(passage)
            title_tags, question_tags = topics(title), topics(q)
            labels = question_tags | (title_tags & topics(body))
            reason = None
            if not all((title, body, q, ans)):
                reason = "empty"
            elif not labels:
                reason = "outside_filter"
            elif split == "test" and (doc in train_titles or passage in train_contexts):
                reason = "overlaps_upstream_train"
            elif CONTACT.search(" ".join((title, body, q, ans))):
                reason = "contact_pattern"
            elif compact(ans) not in compact(body):
                reason = "answer_not_in_context"
            key = (doc, passage, compact(q), compact(ans))
            if not reason and key in seen:
                reason = "duplicate"
            counts[f"{split}/{reason or 'kept'}"] += 1
            if reason:
                continue
            seen.add(key)
            cid = doc + ":" + passage
            docs.setdefault(cid, {"context_id": cid, "doc_id": doc, "context_sha256": passage,
                                  "doc_title": title, "context": body})
            qa.append({"id": f"{split}:{i}", "source_split": split, "source_row": i,
                       "doc_id": doc, "context_id": cid, "topics": sorted(labels),
                       "question": q, "answer_text": ans})
    assert qa and len({x["doc_id"] for x in qa if x["source_split"] == "test"}) > 0
    report = {"revision": REV, "source": URL, "config": "span_extraction_how", "input_sha256": hashes,
              "counts": dict(counts), "contexts": len(docs), "documents": len({x["doc_id"] for x in qa}),
              "topics_multi_label": dict(Counter(t for x in qa for t in x["topics"]))}
    files = {"corpus.jsonl": list(docs.values())}
    for split in ("train", "test"):
        files[split + "_candidates.jsonl"] = [r for r in qa if r["source_split"] == split]
    for name, records in files.items():
        (out / name).write_text("".join(encode(row) + "\n" for row in records), encoding="utf-8")
    (out / "report.json").write_text(encode(report) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
