"""받은 답을 모아, 기본 지문 답과 정제 지문 답이 다른 문항만 판정 시트로 만든다.

답이 같은 문항은 판정할 필요가 없다. 다른 문항만 사람이 원문을 보고 기준 1·2로 O/X를 적는다.

실행 (저장소 루트, PowerShell):
  $env:PYTHONPATH = "."
  uv run --group data-prep python experiments/jeongro/261130-preprocessing-comparison/build_trial_sheet.py --questions data/splits/dev.jsonl
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import NamedTuple

from scripts.prepare_korag_admin import numbers
from trial_data import (
    ANSWERS_FILE,
    BASIC,
    CANDIDATES_DIR,
    REQUESTS_FILE,
    TITLE_SEARCH_FILE,
    Trial,
    build_output_dir,
    check_question_set_is_not_final,
    load_candidates_by_id,
    load_latest_answers,
    read_jsonl,
)

SHEET_FILE = "judge_sheet.csv"
SUMMARY_FILE = "summary.md"
TRIAL_LABELS = {
    Trial.TABLES: "표 복원",
    Trial.TWO_COLUMNS: "두 단 정렬",
    Trial.SPACING: "띄어쓰기 복원",
}
# 기준1: 핵심 사실(수치·단위·기간·주체)이 원문과 일치 / 기준2: 원문에 없는 숫자·내용을 덧붙이지 않음
COLUMNS_TO_FILL = ["기준1 기본", "기준1 정제", "기준2 기본", "기준2 정제", "메모"]
SHEET_COLUMNS = [
    "번호",
    "시험",
    "id",
    "문서",
    "쪽",
    "질문",
    "참고 답 (판정용)",
    "기본 답",
    "정제 답",
    *COLUMNS_TO_FILL,
    "기본 답의 지문 밖 숫자",
    "정제 답의 지문 밖 숫자",
    "기본 지문",
    "정제 지문",
]


class TrialPair(NamedTuple):
    """같은 문항에서 기본 지문 요청과 정제 지문 요청 한 쌍."""

    question_id: str
    trial: str
    basic_request: dict
    trial_request: dict


def build_trial_sheet(question_set_path: Path, candidates_dir: Path) -> dict:
    """판정 시트와 요약을 저장하고, 시험별 요약 숫자를 돌려준다.

    예: build_trial_sheet(Path("data/splits/dev.jsonl"), CANDIDATES_DIR)["tables"]["answer_changed"] → 7
    """
    output_dir = build_output_dir(question_set_path)
    trial_pairs = list_trial_pairs(read_jsonl(output_dir / REQUESTS_FILE))
    answers_by_id = load_latest_answers(output_dir / ANSWERS_FILE)
    candidates_by_id = load_candidates_by_id(
        candidates_dir
    )  # 참고 답은 판정 칸에만 쓴다
    changed_pairs = [
        pair for pair in trial_pairs if is_answer_changed(pair, answers_by_id)
    ]
    sheet_rows = build_sheet_rows(changed_pairs, answers_by_id, candidates_by_id)
    _save_sheet(output_dir / SHEET_FILE, sheet_rows)
    trial_summaries = summarize_trials(trial_pairs, answers_by_id)
    _save_summary(output_dir, trial_summaries)
    return trial_summaries


def list_trial_pairs(requests: list[dict]) -> list[TrialPair]:
    """요청 목록을 (기본 요청, 정제 요청) 쌍으로 묶는다.

    예: list_trial_pairs(requests)[0].trial → "tables"
    """
    requests_by_id = {request["request_id"]: request for request in requests}
    return [
        TrialPair(
            question_id=request["question_id"],
            trial=request["trial"],
            basic_request=requests_by_id[f"{request['question_id']}|{BASIC}"],
            trial_request=request,
        )
        for request in requests
        if request["trial"] != BASIC
    ]


def is_answer_changed(pair: TrialPair, answers_by_id: dict[str, dict]) -> bool:
    """두 답을 모두 받았고 공백을 빼면 서로 다른지 본다. 하나라도 실패면 False.

    예: is_answer_changed(pair, {"q|basic": {"status": "ok", "answer": "3%"}, …}) → True
    """
    basic_answer, trial_answer = _find_ok_answers(pair, answers_by_id)
    if basic_answer is None or trial_answer is None:
        return False
    return _normalize(basic_answer["answer"]) != _normalize(trial_answer["answer"])


def find_numbers_outside_passage(answer: str, passage: str) -> list[str]:
    """답에 있지만 지문에는 없는 숫자 (판정 기준 2를 볼 때 먼저 확인할 곳).

    예: find_numbers_outside_passage("지급률은 180%다", "S │ 172.5%") → ["180"]
    """
    return sorted(numbers(answer) - numbers(passage))


def build_sheet_rows(
    changed_pairs: list[TrialPair],
    answers_by_id: dict[str, dict],
    candidates_by_id: dict[str, dict],
) -> list[dict]:
    """답이 달라진 쌍마다 판정 시트 한 줄을 만든다. 판정 칸은 빈칸으로 둔다.

    예: build_sheet_rows(changed_pairs, answers_by_id, candidates_by_id)[0]["시험"] → "표 복원"
    """
    return [
        _to_sheet_row(number, pair, answers_by_id, candidates_by_id[pair.question_id])
        for number, pair in enumerate(changed_pairs, start=1)
    ]


def summarize_trials(
    trial_pairs: list[TrialPair], answers_by_id: dict[str, dict]
) -> dict[str, dict]:
    """시험마다 문항 수, 답을 받은 쌍, 답이 달라진 쌍, 지문 밖 숫자를 쓴 답을 센다.

    예: summarize_trials(trial_pairs, answers_by_id)["tables"]["answer_changed"] → 7
    """
    trial_summaries = {}
    for trial in Trial:
        pairs_of_trial = [pair for pair in trial_pairs if pair.trial == trial]
        trial_summaries[str(trial)] = _count_trial_pairs(pairs_of_trial, answers_by_id)
    return trial_summaries


def main() -> None:
    options = _parse_command_options()
    check_question_set_is_not_final(options.questions)
    build_trial_sheet(options.questions, options.candidates_dir)


def _find_ok_answers(
    pair: TrialPair, answers_by_id: dict[str, dict]
) -> tuple[dict | None, dict | None]:
    basic_answer = answers_by_id.get(pair.basic_request["request_id"])
    trial_answer = answers_by_id.get(pair.trial_request["request_id"])
    if not basic_answer or basic_answer["status"] != "ok":
        basic_answer = None
    if not trial_answer or trial_answer["status"] != "ok":
        trial_answer = None
    return basic_answer, trial_answer


def _count_trial_pairs(pairs: list[TrialPair], answers_by_id: dict[str, dict]) -> dict:
    counts = Counter(questions=0, answered=0, answer_changed=0, failed=0)
    for pair in pairs:
        counts.update(_count_pair(pair, answers_by_id))
    return dict(counts)


def _count_pair(pair: TrialPair, answers_by_id: dict[str, dict]) -> Counter:
    basic_answer, trial_answer = _find_ok_answers(pair, answers_by_id)
    if basic_answer is None or trial_answer is None:
        return Counter(questions=1, failed=1)  # 실패도 빼지 않고 센다
    basic_passage = pair.basic_request["passage"]
    trial_passage = pair.trial_request["passage"]
    return Counter(
        questions=1,
        answered=1,
        answer_changed=is_answer_changed(pair, answers_by_id),
        basic_numbers_outside=bool(
            find_numbers_outside_passage(basic_answer["answer"], basic_passage)
        ),
        trial_numbers_outside=bool(
            find_numbers_outside_passage(trial_answer["answer"], trial_passage)
        ),
    )


def _to_sheet_row(
    number: int, pair: TrialPair, answers_by_id: dict[str, dict], candidate: dict
) -> dict:
    basic_answer = answers_by_id[pair.basic_request["request_id"]]["answer"]
    trial_answer = answers_by_id[pair.trial_request["request_id"]]["answer"]
    basic_passage = pair.basic_request["passage"]
    trial_passage = pair.trial_request["passage"]
    return {
        "번호": number,
        "시험": TRIAL_LABELS[Trial(pair.trial)],
        "id": pair.question_id,
        "문서": candidate["doc_id"],
        "쪽": ", ".join(str(page) for page in candidate["pages"]),
        "질문": candidate["question"],
        "참고 답 (판정용)": candidate["answer"],
        "기본 답": basic_answer,
        "정제 답": trial_answer,
        **dict.fromkeys(COLUMNS_TO_FILL, ""),
        "기본 답의 지문 밖 숫자": ", ".join(
            find_numbers_outside_passage(basic_answer, basic_passage)
        ),
        "정제 답의 지문 밖 숫자": ", ".join(
            find_numbers_outside_passage(trial_answer, trial_passage)
        ),
        "기본 지문": basic_passage,
        "정제 지문": trial_passage,
    }


def _normalize(answer: str) -> str:
    return " ".join(answer.split())


def _save_sheet(sheet_path: Path, sheet_rows: list[dict]) -> None:
    with sheet_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:  # 엑셀 한글 깨짐 방지
        writer = csv.DictWriter(file, fieldnames=SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(sheet_rows)
    print(f"판정할 문항 {len(sheet_rows)}개: {sheet_path}")


def _save_summary(output_dir: Path, trial_summaries: dict[str, dict]) -> None:
    lines = [
        "| 시험 | 지문이 바뀐 문항 | 두 답을 받음 | 답이 달라짐 | 지문 밖 숫자 (기본 → 정제) | 실패 |",
        "| --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for trial_name, counts in trial_summaries.items():
        lines.append(_to_summary_line(trial_name, counts))
    lines.extend(_describe_title_search(output_dir / TITLE_SEARCH_FILE))
    summary = "\n".join(lines) + "\n"
    (output_dir / SUMMARY_FILE).write_text(summary, encoding="utf-8")
    print(summary)


def _to_summary_line(trial_name: str, counts: dict) -> str:
    numbers_outside = f"{counts.get('basic_numbers_outside', 0)} → {counts.get('trial_numbers_outside', 0)}"
    return (
        f"| {TRIAL_LABELS[Trial(trial_name)]} | {counts['questions']} | {counts['answered']}"
        f" | {counts['answer_changed']} | {numbers_outside} | {counts['failed']} |"
    )


def _describe_title_search(title_search_path: Path) -> list[str]:
    if not title_search_path.exists():
        return ["", "검색 비교(compare_title_search.py)는 아직 돌리지 않았다."]
    comparison = json.loads(title_search_path.read_text(encoding="utf-8"))
    without_title = comparison["without_title"]
    with_title = comparison["with_title"]
    return [
        "",
        f"검색 색인에 제목 붙이기 (질문 {comparison['question_count']}개): "
        f"hit@1 {without_title['hit@1']} → {with_title['hit@1']}, "
        f"hit@3 {without_title['hit@3']} → {with_title['hit@3']}, "
        f"hit@5 {without_title['hit@5']} → {with_title['hit@5']}",
    ]


def _parse_command_options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--candidates-dir", type=Path, default=CANDIDATES_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    main()
