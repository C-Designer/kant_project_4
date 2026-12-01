"""팀 고정 질문 세트로 정제 시험 요청을 만든다: 문항마다 기본 지문 1개 + 시험마다 바뀐 지문 1개.

지문이 기본과 똑같은 시험은 요청을 만들지 않는다. 온도 0이라 답도 같기 때문이다.

실행 (저장소 루트, PowerShell):
  $env:PYTHONPATH = "."
  uv run --group data-prep --with kiwipiepy python experiments/jeongro/261130-preprocessing-comparison/prepare_trials.py --questions data/splits/dev.jsonl
"""

import argparse
import re
from collections import Counter
from collections.abc import Callable
from functools import lru_cache
from itertools import chain
from pathlib import Path

import yaml
from tokenizers import Tokenizer

from scripts.download_korag_admin import DEFAULT_RAW
from scripts.prepare_korag_admin import digest_text
from trial_data import (
    BASIC,
    CANDIDATES_DIR,
    PAGE_SEPARATOR,
    REQUESTS_FILE,
    TRIAL_PAGES_PATH,
    Trial,
    build_output_dir,
    load_question_set,
    read_jsonl,
    write_jsonl,
)

PROMPT_PATH = Path("prompts/qa.yaml")
GENERATION_PATH = Path("config/generation.yaml")
# 보통 어절은 20자를 넘지 않는다. 붙여 쓰는 기관 이름(서울올림픽기념국민체육진흥공단 15자)도 안 걸린다
LONG_HANGUL_RUN = re.compile(r"[가-힣]{20,}")
# 긴 고유명사나 표 칸 한두 개로는 걸리지 않게 한다. 2,964쪽 중 226쪽이 걸린다 (2026-11-30 측정)
MIN_LONG_RUNS = 3
WHITESPACE = re.compile(r"\s+")


def prepare_trials(
    question_set_path: Path, candidates_dir: Path, trial_pages_path: Path
) -> list[dict]:
    """질문 세트의 시험 요청을 만들어 저장하고 돌려준다.

    예: prepare_trials(Path("data/splits/dev.jsonl"), CANDIDATES_DIR, TRIAL_PAGES_PATH)
    """
    questions = load_question_set(question_set_path, candidates_dir)
    trial_pages = {page["page_id"]: page for page in read_jsonl(trial_pages_path)}
    check_basic_passages_match_team(questions, trial_pages)
    prompt_template = yaml.safe_load(PROMPT_PATH.read_text(encoding="utf-8"))
    requests = []
    for question in questions:
        requests.extend(
            build_question_requests(
                question, trial_pages, prompt_template, _restore_spacing_with_kiwi
            )
        )
    _add_input_token_counts(requests, _load_tokenizer(), _load_input_limit())
    write_jsonl(build_output_dir(question_set_path) / REQUESTS_FILE, requests)
    _print_prepare_summary(requests, len(questions))
    return requests


def check_basic_passages_match_team(
    questions: list[dict], trial_pages: dict[str, dict]
) -> None:
    """우리 기본 지문이 팀 후보 지문과 글자까지 같은지 해시로 확인한다. 다르면 멈춘다.

    예: check_basic_passages_match_team(questions, trial_pages) → None (모두 같음)
    """
    missing_page_ids = _list_missing_page_ids(questions, trial_pages)
    if missing_page_ids:
        raise SystemExit(
            f"근거 쪽 {len(missing_page_ids)}개가 추출 결과에 없다: {missing_page_ids[:3]} "
            "→ extract_trial_pages.py를 다시 돌린다."
        )
    mismatched_ids = [
        question["question_id"]
        for question in questions
        if not _has_team_passage(question, trial_pages)
    ]
    if mismatched_ids:
        raise SystemExit(
            f"기본 지문이 팀 후보와 다른 문항 {len(mismatched_ids)}개: {mismatched_ids[:5]} "
            "→ 팀과 같은 PyMuPDF 버전인지 확인한다."
        )


def build_question_requests(
    question: dict,
    trial_pages: dict[str, dict],
    prompt_template: dict,
    restore_spacing: Callable[[str], str],
) -> list[dict]:
    """문항 하나에서 지문이 바뀌는 시험마다 요청을 만들고, 비교 기준 요청을 앞에 붙인다.

    예: build_question_requests(question, trial_pages, prompt_template, restore)[0]["trial"] → "basic"
    """
    page_ids = question["page_ids"]
    basic_passage = build_basic_passage(page_ids, trial_pages)
    trial_requests = []
    for trial in Trial:
        passage = build_trial_passage(trial, page_ids, trial_pages, restore_spacing)
        if passage != basic_passage:  # 지문이 같으면 답도 같아서 물어볼 필요가 없다
            trial_requests.append(
                build_request(question, trial, passage, prompt_template)
            )
    if not trial_requests:
        return []
    basic_request = build_request(question, BASIC, basic_passage, prompt_template)
    return [basic_request, *trial_requests]


def build_basic_passage(page_ids: list[str], trial_pages: dict[str, dict]) -> str:
    """팀 기본 정제 본문을 쪽 순서대로 잇는다. 팀 후보의 지정 지문과 같다.

    예: build_basic_passage(["ab12:p3", "ab12:p4"], trial_pages) → "3쪽 본문\\n\\n4쪽 본문"
    """
    return PAGE_SEPARATOR.join(
        trial_pages[page_id]["basic_text"] for page_id in page_ids
    )


def build_trial_passage(
    trial: Trial,
    page_ids: list[str],
    trial_pages: dict[str, dict],
    restore_spacing: Callable[[str], str],
) -> str:
    """시험에 맞게 고른 쪽 본문을 쪽 순서대로 잇는다.

    예: build_trial_passage(Trial.TABLES, ["ab12:p3"], trial_pages, restore) → "구분 │ 2025 …"
    """
    page_texts = [
        choose_page_text(trial, trial_pages[page_id], restore_spacing)
        for page_id in page_ids
    ]
    return PAGE_SEPARATOR.join(page_texts)


def choose_page_text(
    trial: Trial, trial_page: dict, restore_spacing: Callable[[str], str]
) -> str:
    """시험에 맞는 쪽 본문을 고른다. 시험 대상이 아닌 쪽은 기본 본문을 그대로 쓴다.

    예: choose_page_text(Trial.TWO_COLUMNS, {"has_two_columns": False, "basic_text": "가", …}, restore) → "가"
    """
    basic_text = trial_page["basic_text"]
    if trial == Trial.TABLES:
        return trial_page["table_text"]  # 검증된 표가 없는 쪽은 이미 basic_text와 같다
    if trial == Trial.TWO_COLUMNS:
        return (
            trial_page["layout_text"] if trial_page["has_two_columns"] else basic_text
        )
    if trial == Trial.SPACING:
        if not has_lost_spacing(basic_text):
            return basic_text
        return restore_spacing_keeping_characters(basic_text, restore_spacing)
    raise ValueError(f"모르는 시험: {trial}")


def has_lost_spacing(text: str) -> bool:
    """어절 사이 공백을 잃은 쪽인지 본다: 20자 넘게 붙은 한글 덩어리가 3개 이상이다.

    예: has_lost_spacing("공공기관안전관리등급평가는건설현장등위험한…\\n…\\n…") → True
    """
    return len(LONG_HANGUL_RUN.findall(text)) >= MIN_LONG_RUNS


def restore_spacing_keeping_characters(
    text: str, restore_spacing: Callable[[str], str]
) -> str:
    """띄어쓰기를 복원하되, 공백 아닌 글자가 하나라도 바뀌면 원래 본문을 돌려준다.

    예: restore_spacing_keeping_characters("평가결과를확정", kiwi_space) → "평가 결과를 확정"
    """
    restored_text = restore_spacing(text)
    # 이 시험은 공백만 바꾼다는 전제라서, 글자가 바뀐 복원은 쓰지 않는다 (표 복원 C의 검증과 같은 생각)
    if WHITESPACE.sub("", restored_text) != WHITESPACE.sub("", text):
        return text
    return restored_text


def build_request(
    question: dict, trial_name: str, passage: str, prompt_template: dict
) -> dict:
    """Endpoint에 보낼 요청 하나를 만든다. 참고 답은 넣지 않는다 (판정에만 쓴다).

    예: build_request(question, Trial.TABLES, passage, prompt_template)["request_id"] → "train:1119|tables"
    """
    user_message = prompt_template["user"].format(
        context=passage, question=question["question"]
    )
    return {
        "request_id": f"{question['question_id']}|{trial_name}",
        "question_id": question["question_id"],
        "trial": str(trial_name),
        "prompt_version": prompt_template["version"],
        "passage": passage,
        "system": prompt_template["system"],
        "user": user_message,
    }


def count_input_tokens(system: str, user: str, tokenizer: Tokenizer) -> int:
    """채팅 템플릿(ChatML)까지 넣은 입력 토큰 수. 팀 입력 한도 1,792는 이 값으로 잰다.

    예: count_input_tokens("지시문", "[지문]\\n…", tokenizer) → 812
    """
    # Endpoint가 Qwen3 템플릿으로 몇 토큰 더 붙일 수 있다. 한도 근처 요청은 따로 본다.
    chat_text = (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    )
    return len(tokenizer.encode(chat_text, add_special_tokens=False).ids)


def main() -> None:
    options = _parse_command_options()
    prepare_trials(options.questions, options.candidates_dir, options.trial_pages)


def _list_missing_page_ids(
    questions: list[dict], trial_pages: dict[str, dict]
) -> list[str]:
    gold_page_ids = chain.from_iterable(question["page_ids"] for question in questions)
    return [page_id for page_id in gold_page_ids if page_id not in trial_pages]


def _has_team_passage(question: dict, trial_pages: dict[str, dict]) -> bool:
    basic_passage = build_basic_passage(question["page_ids"], trial_pages)
    return digest_text(basic_passage) == question["context_sha256"]


def _add_input_token_counts(
    requests: list[dict], tokenizer: Tokenizer, input_limit: int
) -> None:
    for request in requests:
        input_tokens = count_input_tokens(request["system"], request["user"], tokenizer)
        request["input_tokens"] = input_tokens
        request["is_over_input_limit"] = input_tokens > input_limit


def _load_tokenizer() -> Tokenizer:
    return Tokenizer.from_file(
        str(DEFAULT_RAW / "tokenizer.json")
    )  # 팀 정제와 같은 토크나이저


def _load_input_limit() -> int:
    generation = yaml.safe_load(GENERATION_PATH.read_text(encoding="utf-8"))
    return generation["context"]["max_input_tokens"]


def _restore_spacing_with_kiwi(text: str) -> str:
    # reset_whitespace=False여도 낱말을 가른 줄바꿈은 붙이기도 한다 (2026-11-30 점검에서 확인)
    return _load_kiwi().space(text, reset_whitespace=False)


@lru_cache
def _load_kiwi():
    # 팀 의존성이 아니라서 실행할 때 --with kiwipiepy로 넣는다
    from kiwipiepy import Kiwi

    return Kiwi()


def _print_prepare_summary(requests: list[dict], question_count: int) -> None:
    request_counts = Counter(request["trial"] for request in requests)
    over_limit_counts = Counter(
        request["trial"] for request in requests if request["is_over_input_limit"]
    )
    print(f"질문 {question_count}개 → 요청 {len(requests)}개")
    for trial_name in [*Trial, BASIC]:
        print(
            f"  {trial_name:12} 요청 {request_counts[trial_name]:3}개"
            f" / 입력 한도 초과 {over_limit_counts[trial_name]}개"
        )


def _parse_command_options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--candidates-dir", type=Path, default=CANDIDATES_DIR)
    parser.add_argument("--trial-pages", type=Path, default=TRIAL_PAGES_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    main()
