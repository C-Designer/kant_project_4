"""시험 지문과 요청 만들기(prepare_trials.py)를 확인한다. kiwi 대신 가짜 복원을 쓴다.

실행 (저장소 루트): uv run --group data-prep --group dev pytest experiments/jeongro/261130-preprocessing-comparison -q
"""

from prepare_trials import (
    build_question_requests,
    build_trial_passage,
    has_lost_spacing,
    restore_spacing_keeping_characters,
)
from trial_data import Trial

PROMPT_TEMPLATE = {
    "version": 0,
    "system": "지문만 근거로 답한다.",
    "user": "[지문]\n{context}\n\n[질문]\n{question}",
}
UNSPACED_LINE = "국민권익위원회는청탁금지법위반신고를접수하면사실관계를확인한다"  # 31자
UNSPACED_TEXT = "\n".join([UNSPACED_LINE] * 3)
SPACED_TEXT = "\n".join(
    ["국민권익위원회는 청탁금지법 위반 신고를 접수하면 사실관계를 확인한다"] * 3
)
INSTITUTION_LIST = (
    "서울올림픽기념국민체육진흥공단\n재단법인대한건설기계안전관리원\n한국가스안전공사"
)


def space_after_object_particle(text: str) -> str:
    """kiwi 대신 쓰는 가짜 복원. '를' 뒤에만 공백을 넣어 바뀐 자리를 눈으로 알아보게 한다."""
    return text.replace("를", "를 ")


def change_a_character(text: str) -> str:
    """글자까지 바꿔 버리는 잘못된 복원을 흉내 낸다."""
    return text.replace("위원회", "위원 회의")


def make_trial_page(
    *,
    basic_text: str = "기본 본문",
    table_text: str | None = None,
    has_two_columns: bool = False,
) -> dict:
    """extract_trial_pages.py가 만드는 쪽 한 줄을 흉내 낸다. 표가 없으면 표 본문 = 기본 본문."""
    return {
        "basic_text": basic_text,
        "layout_text": "두 단 본문",
        "table_text": basic_text if table_text is None else table_text,
        "has_two_columns": has_two_columns,
    }


def make_question(page_ids: list[str]) -> dict:
    return {
        "question_id": "train:1",
        "question": "S등급 지급률은?",
        "answer": "참고 답: 172.5%",
        "page_ids": page_ids,
    }


def test_page_without_spaces_between_words_has_lost_spacing():
    assert has_lost_spacing(UNSPACED_TEXT)


def test_normally_spaced_page_and_short_page_have_not_lost_spacing():
    assert not has_lost_spacing(SPACED_TEXT)
    assert not has_lost_spacing("표지")


def test_list_of_institution_names_written_without_spaces_is_not_flagged():
    assert not has_lost_spacing(INSTITUTION_LIST)


def test_restoration_that_changes_characters_is_thrown_away():
    restored_text = restore_spacing_keeping_characters(
        UNSPACED_TEXT, change_a_character
    )

    assert restored_text == UNSPACED_TEXT


def test_tables_trial_uses_table_text_of_every_gold_page():
    trial_pages = {
        "a:p1": make_trial_page(basic_text="구분\n2025", table_text="구분 │ 2025"),
        "a:p2": make_trial_page(basic_text="표 없는 쪽"),
    }

    passage = build_trial_passage(
        Trial.TABLES, ["a:p1", "a:p2"], trial_pages, space_after_object_particle
    )

    assert passage == "구분 │ 2025\n\n표 없는 쪽"


def test_two_columns_trial_changes_only_pages_with_two_columns():
    trial_pages = {
        "a:p1": make_trial_page(has_two_columns=True),
        "a:p2": make_trial_page(has_two_columns=False),
    }

    passage = build_trial_passage(
        Trial.TWO_COLUMNS, ["a:p1", "a:p2"], trial_pages, space_after_object_particle
    )

    assert passage == "두 단 본문\n\n기본 본문"


def test_spacing_trial_restores_only_pages_that_lost_spacing():
    trial_pages = {
        "a:p1": make_trial_page(basic_text=UNSPACED_TEXT),
        "a:p2": make_trial_page(basic_text=SPACED_TEXT),
    }

    passage = build_trial_passage(
        Trial.SPACING, ["a:p1", "a:p2"], trial_pages, space_after_object_particle
    )

    restored_text = UNSPACED_TEXT.replace("를", "를 ")
    assert passage == f"{restored_text}\n\n{SPACED_TEXT}"


def test_question_whose_passage_no_trial_changes_gets_no_request():
    trial_pages = {"a:p1": make_trial_page(basic_text=SPACED_TEXT)}

    requests = build_question_requests(
        make_question(["a:p1"]),
        trial_pages,
        PROMPT_TEMPLATE,
        space_after_object_particle,
    )

    assert requests == []


def test_question_with_a_table_gets_basic_request_and_table_request():
    trial_pages = {"a:p1": make_trial_page(table_text="구분 │ 2025")}

    requests = build_question_requests(
        make_question(["a:p1"]),
        trial_pages,
        PROMPT_TEMPLATE,
        space_after_object_particle,
    )

    assert [request["trial"] for request in requests] == ["basic", "tables"]
    assert requests[1]["request_id"] == "train:1|tables"
    assert "구분 │ 2025" in requests[1]["user"]


def test_request_never_contains_the_reference_answer():
    trial_pages = {"a:p1": make_trial_page(table_text="구분 │ 2025")}

    requests = build_question_requests(
        make_question(["a:p1"]),
        trial_pages,
        PROMPT_TEMPLATE,
        space_after_object_particle,
    )

    for request in requests:
        assert "참고 답" not in request["system"] + request["user"]
        assert "answer" not in request
