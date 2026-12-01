"""정제 시험 스크립트들이 같이 쓰는 경로, 시험 이름, 파일 읽기·쓰기.

예: load_question_set(Path("data/splits/dev.jsonl"), CANDIDATES_DIR)[0]["question"]
"""

import json
from enum import StrEnum
from pathlib import Path

CANDIDATES_DIR = Path(
    "data/processed/korag_admin"
)  # 팀 기본 정제 결과 (prepare_korag_admin)
CANDIDATE_FILES = ("train_candidates.jsonl", "validation_candidates.jsonl")
TRIALS_DIR = Path("data/processed/korag_admin_trials")
TRIAL_PAGES_PATH = TRIALS_DIR / "pages.jsonl"
REQUESTS_FILE = "requests.jsonl"
ANSWERS_FILE = "answers.jsonl"
TITLE_SEARCH_FILE = "title_search.json"
PAGE_SEPARATOR = (
    "\n\n"  # 팀 후보의 지정 지문(context)이 쪽을 잇는 방식과 같아야 해시가 맞는다
)
BASIC = "basic"  # 비교 기준 요청 이름: 팀 기본 정제 지문 그대로


class Trial(StrEnum):
    """지정 원문을 바꿔 보는 정제 시험. 비교 기준은 언제나 팀 기본 정제 지문이다."""

    TABLES = "tables"  # 검증된 표를 행·열로 (팀 C)
    TWO_COLUMNS = "two_columns"  # 두 단 쪽만 왼쪽 단부터 (팀 B)
    SPACING = "spacing"  # 어절 사이 공백을 잃은 쪽에 띄어쓰기 복원 (kiwi)


def read_jsonl(path: Path) -> list[dict]:
    """JSONL 파일을 줄마다 dict로 읽는다.

    예: read_jsonl(TRIAL_PAGES_PATH)[0]["page_id"] → "5fcd…:p3"
    """
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """dict 목록을 JSONL로 쓴다. 폴더가 없으면 만든다.

    예: write_jsonl(TRIALS_DIR / "dev" / REQUESTS_FILE, requests)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_question_set(question_set_path: Path, candidates_dir: Path) -> list[dict]:
    """팀 고정 질문 세트(question_id 목록)를 팀 후보 문항으로 바꾼다. 최종 문항이면 멈춘다.

    예: load_question_set(Path("data/splits/dev.jsonl"), CANDIDATES_DIR)[0]["page_ids"]
    """
    check_question_set_is_not_final(question_set_path)
    question_ids = [row["question_id"] for row in read_jsonl(question_set_path)]
    candidates_by_id = load_candidates_by_id(candidates_dir)
    missing_ids = [
        question_id
        for question_id in question_ids
        if question_id not in candidates_by_id
    ]
    if missing_ids:
        raise SystemExit(f"팀 후보에 없는 문항 {len(missing_ids)}개: {missing_ids[:5]}")
    return [candidates_by_id[question_id] for question_id in question_ids]


def check_question_set_is_not_final(question_set_path: Path) -> None:
    """최종 문항으로 정제 방식을 고르면 최종 평가가 오염되므로 멈춘다.

    예: check_question_set_is_not_final(Path("data/splits/final.jsonl")) → SystemExit
    """
    if question_set_path.stem == "final":
        raise SystemExit(
            "최종 문항은 시연 버전을 정한 뒤에만 연다 (experiments/README.md 규칙 2). "
            "개발 문항(dev)으로 돌린다."
        )


def load_candidates_by_id(candidates_dir: Path) -> dict[str, dict]:
    """팀 기본 정제의 학습·평가 후보를 question_id로 찾게 모은다. 파일이 없으면 멈춘다.

    예: load_candidates_by_id(CANDIDATES_DIR)["train:1119"]["answer"]
    """
    candidates_by_id = {}
    for file_name in CANDIDATE_FILES:
        path = candidates_dir / file_name
        if not path.exists():
            raise SystemExit(
                f"{path}가 없다. 먼저 팀 정제를 돌린다: "
                "uv run --group data-prep python -m scripts.prepare_korag_admin"
            )
        for candidate in read_jsonl(path):
            candidates_by_id[candidate["question_id"]] = candidate
    return candidates_by_id


def build_output_dir(question_set_path: Path) -> Path:
    """질문 세트마다 결과 폴더를 따로 둔다.

    예: build_output_dir(Path("data/splits/dev.jsonl")) → data/processed/korag_admin_trials/dev
    """
    return TRIALS_DIR / question_set_path.stem


def load_latest_answers(answers_path: Path) -> dict[str, dict]:
    """답 파일을 request_id별 마지막 기록으로 읽는다. 다시 물어본 답이 앞의 실패를 덮는다.

    예: load_latest_answers(TRIALS_DIR / "dev" / ANSWERS_FILE)["train:1119|basic"]["status"] → "ok"
    """
    if not answers_path.exists():
        return {}
    answers_by_id = {}
    for answer in read_jsonl(answers_path):
        answers_by_id[answer["request_id"]] = answer
    return answers_by_id
