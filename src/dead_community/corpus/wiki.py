"""Browse the same bundled passages that the learned retriever indexes."""
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache

from .loading import DATA, read_rows


_CONTEXT_ID = re.compile(r"([0-9a-f]{64}):[0-9a-f]{64}")
TOPIC_KEYS = {"국회": "assembly", "입법": "law", "선거": "election", "정당": "party"}


def document_id_for_context(context_id):
    matched = _CONTEXT_ID.fullmatch(context_id or "")
    return matched[1] if matched else None


def _search_text(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


@lru_cache(maxsize=1)
def _documents():
    grouped = defaultdict(list)
    for row in read_rows(DATA / "corpus.jsonl"):
        grouped[row["doc_id"]].append(row)
    return {
        doc_id: (rows[0]["doc_title"], tuple(row["context"] for row in rows))
        for doc_id, rows in grouped.items()
    }


@lru_cache(maxsize=1)
def _document_topics():
    topics = defaultdict(set)
    for split in ("train", "test"):
        for row in read_rows(DATA / f"{split}_candidates.jsonl"):
            topics[row["doc_id"]].update(TOPIC_KEYS[name] for name in row["topics"] if name in TOPIC_KEYS)
    return {
        doc_id: [key for key in TOPIC_KEYS.values() if key in values]
        for doc_id, values in topics.items()
    }


@lru_cache(maxsize=1)
def _search_index():
    return {
        doc_id: (_search_text(title), tuple(_search_text(text) for text in passages))
        for doc_id, (title, passages) in _documents().items()
    }


def catalog(q="", *, category="", sort="relevance", page=1, page_size=18):
    query = _search_text(q)
    terms = query.split()
    ranked = []
    topics = _document_topics()
    for doc_id, (title, passages) in _search_index().items():
        if category and category not in topics.get(doc_id, []):
            continue
        missing = [term for term in terms if term not in title]
        body_terms = missing or terms
        ordinal = next(
            (i for i, passage in enumerate(passages, 1) if all(term in passage for term in body_terms)),
            None,
        ) if body_terms else None
        if missing and ordinal is None:
            continue
        score = 0 if query == title else 1 if not missing else 2
        ranked.append((score if sort == "relevance" else 0, title, doc_id, ordinal))
    ranked.sort()

    offset = (page - 1) * page_size
    items = []
    for _, _, doc_id, ordinal in ranked[offset:offset + page_size]:
        title, passages = _documents()[doc_id]
        preview = " ".join(passages[(ordinal or 1) - 1].split())
        items.append({
            "doc_id": doc_id, "title": title, "preview": preview[:210],
            "passage": ordinal, "passage_count": len(passages), "topics": topics.get(doc_id, []),
        })
    return {"items": items, "total": len(ranked), "page": page, "page_size": page_size}


def original(doc_id):
    document = _documents().get(doc_id)
    if document is None:
        return None
    title, passages = document
    return {"title": title, "passages": passages, "topics": _document_topics().get(doc_id, [])}
