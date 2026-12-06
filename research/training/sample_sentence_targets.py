"""한 문장 정답 규칙을 정하려고, 공용 train 문항 20개의 정답 조각이 든 문장을 보여 준다.
dev·test 문항은 보지 않는다. Windows에서는 python -X utf8로 실행한다."""

import hashlib
import re
from pathlib import Path

from scripts.freeze_splits import DATA, read_rows

SHARED_SFT_IDS = Path("research/training/shared-sft-ids.jsonl")
SAMPLE_SIZE = 20
# 접두어를 바꾸면 다른 표본이 나온다. 규칙을 다시 정할 때만 바꾼다.
SAMPLE_SALT = "sentence-sample-v1:"
# README 초안 규칙: 마침표·물음표·느낌표 뒤에 공백이 오거나 줄이 바뀌면 문장이 끝난다.
SENTENCE_END = re.compile(r"[.?!](?=\s)|\n")


# 공용 학습 문항에서 표본을 골라, 문항마다 정답 문장을 화면에 찍는다.
# 예: 정답 문장 길이 상한과 가리키는 말 목록을 정하기 전에 한 번 돌린다.
def main() -> None:
    context_by_id = {
        context_record["context_id"]: context_record["context"]
        for context_record in read_rows(DATA / "corpus.jsonl")
    }
    sample_questions = choose_sample(_load_shared_questions(), SAMPLE_SIZE)
    for number, question in enumerate(sample_questions, start=1):
        print(_to_report(number, question, context_by_id[question["context_id"]]))


# 문항을 접두어 붙인 id의 해시 순서로 늘어놓고 앞에서 size개를 고른다.
# 예: 누가 돌려도 같은 표본 20개를 받아야 할 때.
def choose_sample(questions: list[dict], size: int) -> list[dict]:
    return sorted(questions, key=_hash_order)[:size]


# 지문에서 정답 조각이 처음 나오는 곳의 문장을 돌려준다. 조각이 없으면 빈 문자열이다.
# 예: "｢법원조직법｣ 개정을 통해"를 그 조각이 든 문장 전체로 넓힐 때.
def find_answer_sentence(context: str, answer_text: str) -> str:
    answer_start = context.find(answer_text)
    if answer_start < 0:
        return ""
    sentence_start = _find_sentence_start(context, answer_start)
    sentence_end = _find_sentence_end(context, answer_start + len(answer_text))
    return context[sentence_start:sentence_end].strip()


# 공용 1,658문항을 id 목록 순서대로 train 문항 줄로 바꿔 읽는다.
# 예: 표본을 고르기 전에 한 번 부른다.
def _load_shared_questions() -> list[dict]:
    question_by_id = {
        question["id"]: question
        for question in read_rows(DATA / "train_candidates.jsonl")
    }
    return [question_by_id[id_record["id"]] for id_record in read_rows(SHARED_SFT_IDS)]


# 접두어 붙인 문항 id의 sha256을 정렬 열쇠로 돌려준다.
# 예: choose_sample이 문서별로 몰린 원래 순서를 섞을 때.
def _hash_order(question: dict) -> str:
    return hashlib.sha256((SAMPLE_SALT + question["id"]).encode("utf-8")).hexdigest()


# 위치 앞에서 가장 가까운 문장 끝의 바로 뒤 위치를 돌려준다. 없으면 0이다.
# 예: 정답 조각이 든 문장이 어디서 시작하는지 찾을 때.
def _find_sentence_start(context: str, position: int) -> int:
    sentence_ends = list(SENTENCE_END.finditer(context, 0, position))
    if not sentence_ends:
        return 0
    return sentence_ends[-1].end()


# 위치부터 처음 나오는 문장 끝의 바로 뒤 위치를 돌려준다. 없으면 지문 끝이다.
# 예: 정답 조각이 든 문장이 어디서 끝나는지 찾을 때.
def _find_sentence_end(context: str, position: int) -> int:
    sentence_end = SENTENCE_END.search(context, position)
    if sentence_end is None:
        return len(context)
    return sentence_end.end()


# 표본 하나를 사람이 읽기 좋은 몇 줄로 만든다.
# 예: main이 표본마다 화면에 찍을 때.
def _to_report(number: int, question: dict, context: str) -> str:
    answer_text = question["answer_text"]
    answer_sentence = find_answer_sentence(context, answer_text)
    # 조각이 두 번 이상 나오면 첫 번째로 넓힌 것이라, 맞는 문장인지 따로 봐야 한다
    answer_count = context.count(answer_text)
    return "\n".join(
        [
            f"[{number}] {question['id']} · 조각이 지문에 {answer_count}번 나온다",
            f"질문: {question['question']}",
            f"조각: {answer_text}",
            f"문장({len(answer_sentence)}자): {answer_sentence}",
            "",
        ]
    )


if __name__ == "__main__":
    main()
