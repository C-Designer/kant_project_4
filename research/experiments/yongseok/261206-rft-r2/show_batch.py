"""변환 묶음 일부를 사람이 읽기 좋게 출력한다. python -X utf8 research/experiments/yongseok/261206-rft-r2/show_batch.py train-01 1 20"""
import json
import sys
from pathlib import Path

name, start, end = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
for line in Path(f"outputs/rft-r2/convert/batches/{name}.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    if start <= r["n"] <= end:
        print(f"===== n={r['n']} id={r['id']} persona={r['persona']} task={r['task']}")
        print("question:", r["question"])
        for k in ("topic", "content", "forbidden", "title", "passage"):
            if k in r:
                print(f"{k}:", r[k])
