"""학습·개발·최종 평가 분할에 같은 문서나 같은 지문이 섞였는지 검사한다.

과제 평가 항목 2 "학습 자료와 평가 자료 분리"의 문서 중복 확인 결과를 만든다.

    uv run python scripts/check_splits.py [분할 폴더]

- 같은 doc_id 가 두 분할에 있으면 실패 (종료 코드 1).
- doc_id 는 다른데 context_sha256 이 같으면 경고로 건수를 출력한다.
  (FinDart 처럼 다른 문서 ID에 같은 지문이 실릴 수 있다. 평가에 포함했다면 결과에 건수를 적는다.)
"""

from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

SPLITS = ("train", "dev", "final")


def load(split_dir: Path) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {}
    for name in SPLITS:
        path = split_dir / f"{name}.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            rows[name] = [json.loads(line) for line in f if line.strip()]
    return rows


def check(rows: dict[str, list[dict]]) -> tuple[list[str], list[str]]:
    """(오류 목록, 경고 목록)을 돌려준다."""
    errors: list[str] = []
    warnings: list[str] = []

    for name, items in rows.items():
        ids = [r["question_id"] for r in items]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            errors.append(f"{name}: question_id 중복 {len(dup)}건 (예: {dup[:3]})")

    for a, b in combinations(rows, 2):
        docs_a = {r["doc_id"] for r in rows[a]}
        docs_b = {r["doc_id"] for r in rows[b]}
        shared_docs = sorted(docs_a & docs_b)
        if shared_docs:
            errors.append(f"{a}∩{b}: 같은 문서 {len(shared_docs)}건 (예: {shared_docs[:3]})")

        ctx_a = {r["context_sha256"] for r in rows[a] if r.get("context_sha256")}
        same_ctx = [
            r["question_id"]
            for r in rows[b]
            if r.get("context_sha256") in ctx_a and r["doc_id"] not in docs_a
        ]
        if same_ctx:
            warnings.append(
                f"{a}∩{b}: 문서 ID는 다르지만 지문이 같은 {b} 문항 {len(same_ctx)}건 (예: {same_ctx[:3]})"
            )
    return errors, warnings


def main() -> int:
    split_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/splits")
    rows = load(split_dir)
    if not rows:
        print(f"{split_dir} 에 분할 파일이 아직 없습니다 (train.jsonl, dev.jsonl, final.jsonl).")
        return 0

    for name, items in rows.items():
        print(f"{name}: 문항 {len(items)}개, 문서 {len({r['doc_id'] for r in items})}개")

    errors, warnings = check(rows)
    for w in warnings:
        print(f"경고  {w}")
    for e in errors:
        print(f"오류  {e}")
    if not errors:
        print("문서 중복 없음")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
