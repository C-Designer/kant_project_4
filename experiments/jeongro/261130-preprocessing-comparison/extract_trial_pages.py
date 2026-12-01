"""후보 문항의 근거 쪽을 팀 추출 함수로 세 번 뽑아 둔다: 기본(A), 두 단 정렬(B), 표 복원(C).

정제 시험(prepare_trials.py)이 이 결과를 읽는다. 무거운 단계라 한 번만 돌린다.
먼저 팀 정제로 후보 파일을 만든다: uv run --group data-prep python -m scripts.prepare_korag_admin

실행 (저장소 루트, PowerShell):
  $env:PYTHONPATH = "."
  uv run --group data-prep python experiments/jeongro/261130-preprocessing-comparison/extract_trial_pages.py
"""

import argparse
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

from scripts.download_korag_admin import DEFAULT_RAW, FILES
from scripts.korag_corpus import stage_pdf_catalog
from scripts.korag_layout import build_layout_profile, extract_layout
from scripts.korag_pdf import extract_page
from scripts.korag_tables import extract_structured
from trial_data import (
    CANDIDATES_DIR,
    TRIAL_PAGES_PATH,
    load_candidates_by_id,
    write_jsonl,
)


def extract_trial_pages(candidates_dir: Path, output_path: Path, workers: int) -> int:
    """후보 문항의 근거 쪽을 세 방식으로 뽑아 저장하고, 저장한 쪽 수를 돌려준다.

    예: extract_trial_pages(CANDIDATES_DIR, TRIAL_PAGES_PATH, workers=4) → 712
    """
    candidates = load_candidates_by_id(candidates_dir).values()
    page_numbers_by_pdf = collect_gold_page_numbers(candidates)
    with TemporaryDirectory() as work_dir:
        stage_pdf_catalog(
            _list_source_files(), Path(work_dir)
        )  # Parquet에서 PDF를 푼다
        trial_pages = _extract_pdfs_in_parallel(
            Path(work_dir), page_numbers_by_pdf, workers
        )
    write_jsonl(output_path, trial_pages)
    return len(trial_pages)


def collect_gold_page_numbers(candidates) -> dict[str, set[int]]:
    """후보의 page_ids("<PDF SHA-256>:p<쪽>")를 PDF별 쪽 번호로 모은다.

    예: collect_gold_page_numbers([{"page_ids": ["ab12:p3"]}]) → {"ab12": {3}}
    """
    page_numbers_by_pdf = defaultdict(set)
    for candidate in candidates:
        for page_id in candidate["page_ids"]:
            pdf_sha256, page_number = split_page_id(page_id)
            page_numbers_by_pdf[pdf_sha256].add(page_number)
    return dict(page_numbers_by_pdf)


def split_page_id(page_id: str) -> tuple[str, int]:
    """팀 page_id를 PDF 해시와 쪽 번호(1부터)로 나눈다.

    예: split_page_id("ab12:p3") → ("ab12", 3)
    """
    pdf_sha256, page_number = page_id.rsplit(":p", 1)
    return pdf_sha256, int(page_number)


def build_trial_page(
    page: pymupdf.Page, layout_profile: frozenset, page_id: str
) -> dict:
    """한 쪽을 기본(A)·두 단 정렬(B)·표 복원(C)으로 뽑아 한 줄로 만든다.

    예: build_trial_page(pdf[2], layout_profile, "ab12:p3")["has_two_columns"] → False
    """
    basic = extract_page(page)  # 팀 기본 정제와 같은 함수라 후보 지문과 글자까지 같다
    layout = extract_layout(page, layout_profile)
    tables = extract_structured(
        page, base=basic
    )  # 검증된 표 자리만 바꾸고 나머지는 basic
    return {
        "page_id": page_id,
        "basic_text": basic["text"],
        "layout_text": layout["text"],
        "table_text": tables["text"],
        "has_two_columns": bool(layout["layout"]["two_column_sections"]),
        "validated_table_count": tables["structured_table_count"],
    }


def main() -> None:
    options = _parse_command_options()
    page_count = extract_trial_pages(
        options.candidates_dir, options.output, options.workers
    )
    print(f"근거 쪽 {page_count}개를 저장했다: {options.output}")


def _list_source_files() -> tuple[Path, ...]:
    return tuple(DEFAULT_RAW / name for name in FILES if name.startswith("sources/"))


def _extract_pdfs_in_parallel(
    work_dir: Path, page_numbers_by_pdf: dict[str, set[int]], workers: int
) -> list[dict]:
    tasks = [
        (work_dir / f"{pdf_sha256}.pdf", pdf_sha256, sorted(page_numbers))
        for pdf_sha256, page_numbers in page_numbers_by_pdf.items()
    ]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        pages_per_pdf = list(executor.map(_extract_pdf_pages, tasks))
    return list(chain.from_iterable(pages_per_pdf))


def _extract_pdf_pages(task: tuple[Path, str, list[int]]) -> list[dict]:
    pdf_path, pdf_sha256, page_numbers = task
    with pymupdf.open(pdf_path) as pdf:
        layout_profile = build_layout_profile(
            pdf
        )  # 반복 머리말은 문서 전체를 보고 찾는다
        return [
            build_trial_page(pdf[number - 1], layout_profile, f"{pdf_sha256}:p{number}")
            for number in page_numbers
        ]


def _parse_command_options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidates-dir", type=Path, default=CANDIDATES_DIR)
    parser.add_argument("--output", type=Path, default=TRIAL_PAGES_PATH)
    parser.add_argument(
        "--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2)
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
