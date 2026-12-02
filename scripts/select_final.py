"""Select the final panel from frozen candidate metadata only."""
import hashlib
from collections import Counter, defaultdict

SEED = "dead-community-final-100-v1"
SIZE = 100


def rank(identifier):
    return hashlib.sha256(f"{SEED}:{identifier}".encode()).digest()


def select_final(pool, topics):
    by_doc = defaultdict(list)
    for row in pool:
        by_doc[row["doc_id"]].append(row["question_id"])
    selected = [min(by_doc[doc], key=rank) for doc in sorted(by_doc)]
    used = Counter({doc: 1 for doc in by_doc})
    docs = {qid: doc for doc, ids in by_doc.items() for qid in ids}
    total = Counter(tag for qid in docs for tag in topics[qid])
    counts = Counter(tag for qid in selected for tag in topics[qid])
    remaining = set(docs).difference(selected)

    def priority(qid):
        # Reduction in squared error to the proportional tag targets, scaled by N.
        gain = sum(2 * (SIZE * total[tag] - len(pool) * counts[tag]) - len(pool)
                   for tag in topics[qid])
        return used[docs[qid]], -gain, rank(qid), qid

    while len(selected) < SIZE:
        qid = min(remaining, key=priority)
        remaining.remove(qid)
        selected.append(qid)
        used[docs[qid]] += 1
        counts.update(topics[qid])
    chosen = set(selected)
    return sorted((r for r in pool if r["question_id"] in chosen), key=lambda r: r["question_id"])
