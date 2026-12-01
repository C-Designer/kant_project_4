"""검색 색인 제목 비교(compare_title_search.py)의 순위·적중률 계산을 확인한다.

실행 (저장소 루트): uv run --group data-prep --group dev pytest experiments/jeongro/261130-preprocessing-comparison -q
"""

from compare_title_search import (
    add_title_words,
    count_hit_rate,
    find_gold_rank,
    to_title,
)


def test_gold_rank_is_the_position_of_the_highest_gold_page():
    rank = find_gold_rank([0.1, 0.9, 0.5], ["a", "b", "c"], {"a", "c"})

    assert rank == 2


def test_gold_rank_is_none_when_no_gold_page_is_indexed():
    rank = find_gold_rank([0.1, 0.9], ["a", "b"], {"z"})

    assert rank is None


def test_hit_rate_counts_only_ranks_within_k():
    assert count_hit_rate([1, 4, None], 3) == 0.333


def test_title_words_come_before_page_words():
    search_pages = [{"doc_id": "2016년 조정사례집.pdf"}]
    title_words_by_doc = {"2016년 조정사례집.pdf": ["조정", "사례집"]}

    titled_page_words = add_title_words(search_pages, [["민원"]], title_words_by_doc)

    assert titled_page_words == [["조정", "사례집", "민원"]]


def test_document_named_by_hash_gets_no_title():
    assert to_title("sha256:ab12") == ""
    assert to_title("2016년 조정사례집.pdf") == "2016년 조정사례집"
