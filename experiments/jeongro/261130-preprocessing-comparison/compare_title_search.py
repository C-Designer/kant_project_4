"""검색 색인의 쪽마다 문서 제목을 붙이면 BM25가 근거 쪽을 더 위로 올리는지 잰다. 모델은 부르지 않는다.

실행 (저장소 루트, PowerShell):
  $env:PYTHONPATH = "."
  uv run --group data-prep --with kiwipiepy python experiments/jeongro/261130-preprocessing-comparison/compare_title_search.py --questions data/splits/dev.jsonl
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from trial_data import (
    CANDIDATES_DIR,
    TITLE_SEARCH_FILE,
    build_output_dir,
    load_question_set,
    read_jsonl,
)

SEARCH_PAGES_FILE = "pages.jsonl"  # 팀 기본 정제의 검색용 전체 쪽
HIT_RANKS = (1, 3, 5)
TOP_K = 3  # config/generation.yaml의 context.top_k
# 명사·외국어·숫자·한자·용언·어근만 남긴다 (개인 실험에서 hit@5 0.91을 낸 규칙)
KEPT_WORD_TAGS = ("NN", "SL", "SN", "SH", "VV", "VA", "XR")


def compare_title_search(question_set_path: Path, candidates_dir: Path) -> dict:
    """제목 없는 색인과 제목 붙인 색인에서 근거 쪽 순위를 비교한 결과를 돌려준다.

    예: compare_title_search(Path("data/splits/dev.jsonl"), CANDIDATES_DIR)["with_title"]["hit@3"] → 0.86
    """
    questions = load_question_set(question_set_path, candidates_dir)
    search_pages = load_search_pages(candidates_dir / SEARCH_PAGES_FILE)
    page_ids = [page["page_id"] for page in search_pages]
    page_words = tokenize_for_search([page["text"] for page in search_pages])
    title_words_by_doc = _tokenize_titles(search_pages)
    titled_page_words = add_title_words(search_pages, page_words, title_words_by_doc)
    question_words = tokenize_for_search(
        [question["question"] for question in questions]
    )
    gold_page_ids = [set(question["page_ids"]) for question in questions]
    plain_ranks = find_gold_ranks(question_words, page_words, page_ids, gold_page_ids)
    titled_ranks = find_gold_ranks(
        question_words, titled_page_words, page_ids, gold_page_ids
    )
    return build_search_comparison(questions, plain_ranks, titled_ranks)


def load_search_pages(pages_path: Path) -> list[dict]:
    """팀 검색용 쪽을 읽는다. 팀 규칙대로 빈 쪽과 판독 불가 쪽은 색인에서 뺀다.

    예: len(load_search_pages(CANDIDATES_DIR / "pages.jsonl")) → 2899
    """
    return [
        page
        for page in read_jsonl(pages_path)
        if page["text"] and "unreadable_text" not in page["flags"]
    ]


def to_title(doc_id: str) -> str:
    """문서 ID(PDF 파일명)에서 검색에 붙일 제목을 만든다. 이름이 겹쳐 해시가 된 문서는 제목이 없다.

    예: to_title("2016년 조정사례집.pdf") → "2016년 조정사례집"
    """
    if doc_id.startswith("sha256:"):
        return ""
    return doc_id.removesuffix(".pdf")


def add_title_words(
    search_pages: list[dict],
    page_words: list[list[str]],
    title_words_by_doc: dict[str, list[str]],
) -> list[list[str]]:
    """쪽마다 문서 제목의 낱말을 앞에 붙인다. 본문 낱말은 그대로 둔다.

    예: add_title_words([{"doc_id": "편람.pdf"}], [["지급률"]], {"편람.pdf": ["편람"]}) → [["편람", "지급률"]]
    """
    return [
        title_words_by_doc[page["doc_id"]] + words
        for page, words in zip(search_pages, page_words, strict=True)
    ]


def tokenize_for_search(texts: list[str]) -> list[list[str]]:
    """kiwi 형태소 중 뜻을 지닌 품사만 남겨 BM25 낱말로 쓴다.

    예: tokenize_for_search(["5급 합격선은?"]) → [["5", "급", "합격", "선"]]
    """
    return [_keep_meaning_words(tokens) for tokens in _load_kiwi().tokenize(texts)]


def find_gold_ranks(
    question_words: list[list[str]],
    corpus_words: list[list[str]],
    page_ids: list[str],
    gold_page_ids: list[set[str]],
) -> list[int | None]:
    """질문마다 가장 위에 오른 근거 쪽의 순위를 구한다.

    예: find_gold_ranks([["합격"]], [["합격"], ["예산"]], ["a", "b"], [{"a"}]) → [1]
    """
    bm25 = BM25Okapi(corpus_words)
    return [
        find_gold_rank(bm25.get_scores(words), page_ids, gold)
        for words, gold in zip(question_words, gold_page_ids, strict=True)
    ]


def find_gold_rank(scores, page_ids: list[str], gold_page_ids: set[str]) -> int | None:
    """점수 순으로 줄 세웠을 때 가장 위에 있는 근거 쪽의 순위(1부터). 색인에 없으면 None.

    예: find_gold_rank([0.1, 0.9, 0.5], ["a", "b", "c"], {"c"}) → 2
    """
    order = np.argsort(
        -np.asarray(scores), kind="stable"
    )  # 점수가 같으면 색인 순서대로
    for rank, page_index in enumerate(order, start=1):
        if page_ids[page_index] in gold_page_ids:
            return rank
    return None


def count_hit_rate(ranks: list[int | None], k: int) -> float:
    """근거 쪽이 상위 k 안에 든 문항의 비율.

    예: count_hit_rate([1, 4, None], 3) → 0.333
    """
    hits = sum(_is_within(rank, k) for rank in ranks)
    return round(hits / len(ranks), 3)


def build_search_comparison(
    questions: list[dict],
    plain_ranks: list[int | None],
    titled_ranks: list[int | None],
) -> dict:
    """두 색인의 hit@k와, 상위 3쪽에 새로 들어오거나 빠진 문항을 모은다.

    예: build_search_comparison(questions, [1, 5], [1, 2])["gained_top_k"] → ["train:12"]
    """
    question_ids = [question["question_id"] for question in questions]
    return {
        "question_count": len(questions),
        "without_title": {
            f"hit@{k}": count_hit_rate(plain_ranks, k) for k in HIT_RANKS
        },
        "with_title": {f"hit@{k}": count_hit_rate(titled_ranks, k) for k in HIT_RANKS},
        "gained_top_k": _list_ids_entering_top_k(
            question_ids, plain_ranks, titled_ranks
        ),
        "lost_top_k": _list_ids_entering_top_k(question_ids, titled_ranks, plain_ranks),
        "ranks": _pair_ranks(question_ids, plain_ranks, titled_ranks),
    }


def main() -> None:
    options = _parse_command_options()
    comparison = compare_title_search(options.questions, options.candidates_dir)
    output_path = build_output_dir(options.questions) / TITLE_SEARCH_FILE
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _print_search_summary(comparison, output_path)


def _keep_meaning_words(tokens) -> list[str]:
    return [token.form for token in tokens if token.tag.startswith(KEPT_WORD_TAGS)]


def _tokenize_titles(search_pages: list[dict]) -> dict[str, list[str]]:
    doc_ids = sorted({page["doc_id"] for page in search_pages})
    title_words = tokenize_for_search([to_title(doc_id) for doc_id in doc_ids])
    return dict(zip(doc_ids, title_words, strict=True))


def _is_within(rank: int | None, k: int) -> bool:
    return rank is not None and rank <= k


def _list_ids_entering_top_k(
    question_ids: list[str], before_ranks: list, after_ranks: list
) -> list[str]:
    rank_rows = zip(question_ids, before_ranks, after_ranks, strict=True)
    return [
        question_id
        for question_id, before, after in rank_rows
        if not _is_within(before, TOP_K) and _is_within(after, TOP_K)
    ]


def _pair_ranks(question_ids: list[str], plain_ranks: list, titled_ranks: list) -> list:
    rank_rows = zip(question_ids, plain_ranks, titled_ranks, strict=True)
    return [
        {"question_id": question_id, "without_title": plain, "with_title": titled}
        for question_id, plain, titled in rank_rows
    ]


@lru_cache
def _load_kiwi():
    # 팀 의존성이 아니라서 실행할 때 --with kiwipiepy로 넣는다
    from kiwipiepy import Kiwi

    return Kiwi()


def _print_search_summary(comparison: dict, output_path: Path) -> None:
    print(f"질문 {comparison['question_count']}개, 결과: {output_path}")
    for name in ("without_title", "with_title"):
        hits = "  ".join(
            f"{key} {value:.3f}" for key, value in comparison[name].items()
        )
        print(f"  {name:14} {hits}")
    print(f"  상위 {TOP_K}쪽에 새로 든 문항 {len(comparison['gained_top_k'])}개")
    print(f"  상위 {TOP_K}쪽에서 빠진 문항 {len(comparison['lost_top_k'])}개")


def _parse_command_options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--candidates-dir", type=Path, default=CANDIDATES_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    main()
