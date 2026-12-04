"""Export blind dev questions or score ranked evidence from an independent retriever."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from research.evaluation.questions import evaluation_questions
from research.evaluation.run_dev import Inputs
from scripts.freeze_splits import DATA, read_rows


def blind_questions(dev):
    return [{"id": q["id"], "question": q["question"]} for q in dev]


def write_rows(path, rows):
    with path.open("x") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def evaluate(dev, rows, corpus_ids, inputs):
    by_id = {r["id"]: r for r in rows}
    if len(rows) != len(by_id) or set(by_id) != {q["id"] for q in dev}:
        raise ValueError("Expected one row per dev ID, including failed queries")
    details, times = [], []
    for q in dev:
        r = by_id[q["id"]]
        hits, ms, status = r["hits"], r["latency_ms"], r["status"]
        if type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0:
            raise ValueError(f"Invalid latency for {q['id']}")
        if status not in ("ok", "failed") or not isinstance(hits, list) or len(hits) > 5 or (status == "failed" and hits):
            raise ValueError(f"Invalid status or hits for {q['id']}")
        for h in hits:
            if h["context_id"] not in corpus_ids or not all(isinstance(h[k], str) and h[k].strip() for k in ("text", "title")):
                raise ValueError(f"Unmapped or empty evidence for {q['id']}")
        ranked = [h["context_id"] for h in hits]
        messages, packed = inputs.pack(q["question"], [(h["context_id"], h["title"], h["text"]) for h in hits])
        if status == "ok":
            times.append(ms)
        details.append({"id": q["id"], "status": status, "latency_ms": ms, "ranked_contexts": ranked,
                        "packed_contexts": packed, "messages": messages, "input_tokens": inputs.length(messages),
                        "hit_at_5": q["context_id"] in ranked, "input_hit": q["context_id"] in packed})
    return details, {"questions": len(dev), "ok": len(times), "failed": len(dev) - len(times),
                     "hit_at_5_count": sum(d["hit_at_5"] for d in details),
                     "input_hit_count": sum(d["input_hit"] for d in details),
                     "input_cap": inputs.cap, "successful_latency_ms_median": median(times) if times else None}


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("export").add_argument("--out", required=True, type=Path)
    score = sub.add_parser("score")
    score.add_argument("--results", required=True, type=Path)
    score.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    dev = evaluation_questions("dev")
    if args.action == "export":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_rows(args.out, blind_questions(dev))
        return
    details, summary = evaluate(dev, read_rows(args.results), {d["context_id"] for d in read_rows(DATA / "corpus.jsonl")}, Inputs("dev"))
    args.out.mkdir(parents=True, exist_ok=False)
    write_rows(args.out / "per-query.jsonl", details)
    result = json.dumps(summary, ensure_ascii=False, indent=2)
    (args.out / "summary.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
