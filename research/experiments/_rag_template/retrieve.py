"""Standalone example. Replace the search implementation in your own copy."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from time import perf_counter


def tokens(text):
    return set(re.findall(r"[가-힣a-z0-9]+", text.lower()))


def main():
    parser = argparse.ArgumentParser()
    for name in ("corpus", "queries", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    docs = [json.loads(line) for line in args.corpus.read_text().splitlines()]
    index = defaultdict(list)
    for i, doc in enumerate(docs):
        for term in tokens(doc["doc_title"] + " " + doc["context"]):
            index[term].append(i)
    with args.queries.open() as queries, args.out.open("x") as out:
        for line in queries:
            q = json.loads(line)
            start = perf_counter()
            scores = defaultdict(int)
            for term in tokens(q["question"]):
                for i in index.get(term, ()):
                    scores[i] += 1
            best = sorted(scores, key=lambda i: (-scores[i], docs[i]["context_id"]))[:5]
            hits = [{"context_id": docs[i]["context_id"], "title": docs[i]["doc_title"],
                     "text": docs[i]["context"]} for i in best]
            row = {"id": q["id"], "status": "ok", "hits": hits,
                   "latency_ms": (perf_counter() - start) * 1000}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
