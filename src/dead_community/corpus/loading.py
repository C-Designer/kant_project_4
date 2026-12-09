"""finance-legal-mrc 말뭉치 jsonl 읽기."""
import json
from pathlib import Path

DATA = Path("data/datasets/finance-legal-mrc")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]
