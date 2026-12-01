"""판정 시트(build_trial_sheet.py)의 답 비교와 집계 규칙을 확인한다.

실행 (저장소 루트): uv run --group data-prep --group dev pytest experiments/jeongro/261130-preprocessing-comparison -q
"""

from build_trial_sheet import (
    find_numbers_outside_passage,
    is_answer_changed,
    list_trial_pairs,
    summarize_trials,
)


def make_requests_for_one_question() -> list[dict]:
    return [
        {
            "request_id": "train:1|basic",
            "question_id": "train:1",
            "trial": "basic",
            "passage": "구분\n2025\nS\n172.5%",
        },
        {
            "request_id": "train:1|tables",
            "question_id": "train:1",
            "trial": "tables",
            "passage": "구분 │ 2025\nS │ 172.5%",
        },
    ]


def test_answers_differing_only_in_whitespace_are_not_changed():
    pair = list_trial_pairs(make_requests_for_one_question())[0]
    answers_by_id = {
        "train:1|basic": {"status": "ok", "answer": "S등급은  172.5%다."},
        "train:1|tables": {"status": "ok", "answer": "S등급은 172.5%다.\n"},
    }

    assert not is_answer_changed(pair, answers_by_id)


def test_failed_answer_is_counted_as_failure_not_as_change():
    pair = list_trial_pairs(make_requests_for_one_question())[0]
    answers_by_id = {
        "train:1|basic": {"status": "ok", "answer": "172.5%"},
        "train:1|tables": {"status": "failed", "error": "HTTP 503"},
    }

    trial_summaries = summarize_trials([pair], answers_by_id)

    assert trial_summaries["tables"]["failed"] == 1
    assert trial_summaries["tables"]["answer_changed"] == 0


def test_number_missing_from_the_passage_is_reported():
    assert find_numbers_outside_passage("지급률은 180%다", "S │ 172.5%") == ["180"]
