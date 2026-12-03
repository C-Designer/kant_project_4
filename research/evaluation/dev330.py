"""Export the combined manifest or a blank review sheet from the repository root."""
import argparse
import csv
import json
import sys
from pathlib import Path

DEV = Path("data/splits/dev.jsonl")
THREADS = Path("research/evaluation/dev/dev330-threads.jsonl")


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def service_cases():
    for t in read(THREADS):
        shared = dict(post=t["post"], evidence=t["evidence"])
        yield (t["id"] + "-P", "post", dict(shared, parent=None, recent=[], target=t["post"]), t["post_expect"])
        parents = [b["parent"] for b in t["branches"]]
        for i, (suffix, branch) in enumerate(zip("AB", t["branches"], strict=True)):
            context = dict(shared, parent=parents[i], recent=parents, target=t["target"])
            yield (t["id"] + "-" + suffix, "reply", context, branch["expect"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", choices=["manifest", "inputs", "review"])
    mode = parser.parse_args().output
    cases = list(service_cases())
    if mode == "review":
        out = csv.writer(sys.stdout)
        out.writerow(["id", "구분", "기대 행동", "모델 답글", "정확성", "입력 근거", "댓글 맥락", "판정 이유"])
        for key, kind, _, expect in cases:
            out.writerow([key, kind, expect, "", "", "", "", ""])
    elif mode == "manifest":
        for row in read(DEV):
            print(json.dumps(dict(id=row["question_id"], kind="qa")))
        for key, kind, _, _ in cases:
            print(json.dumps(dict(id=key, kind=kind)))
    else:
        for key, _, context, _ in cases:
            print(json.dumps(dict(id=key, context=context), ensure_ascii=False))


if __name__ == "__main__":
    main()
