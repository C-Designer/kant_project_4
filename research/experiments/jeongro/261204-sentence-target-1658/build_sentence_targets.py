"""문장 단위 정답(팀원 2)의 train.jsonl·dev.jsonl·summary.json을 만든다. 같은 입력이면 늘 같은 파일이 나온다.
정답 = answer_text가 든 지문 문장에 배정 페르소나의 말끝(a3+: ~임 또는 반말, 일부 ㅋㅋ)을 입히고 [S1]을 붙인 것.
Windows에서는 community.yaml이 CRLF라 --prompt로 LF 사본(git show HEAD:prompts/community.yaml)을 넘긴다."""

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

from research.evaluation import community_inputs
from research.evaluation.questions import evaluation_questions
from research.evaluation.run_dev import Inputs
from research.training.sample_sentence_targets import find_answer_sentence
from scripts.freeze_splits import DATA, read_rows

SHARED_SFT_IDS = Path("research/training/shared-sft-ids.jsonl")
TRAIN_PERSONAS = Path("research/training/community-personas.jsonl")
DEFAULT_OUT_DIR = Path("outputs/sentence-target")
# 길이 한도는 학습 코드(train_sentence_target.py)와 같다. 정답 한도에는 끝 토큰(<|im_end|>·줄바꿈)이 들어간다
MAX_INPUT_TOKENS = 3584
MAX_ANSWER_TOKENS = 512
MAX_TOTAL_TOKENS = 4096
MAX_SENTENCE_CHARS = 200
CITATION = " [S1]"
# dev의 전항록·철민 줄은 loss에서 빠지므로 answer_text만 넣는다
NO_CITATION = ""

# 페르소나 말끝 갈래는 prompts/community.yaml v5의 말투 예시에서 읽었다
BANMAL_PERSONAS = ("notice_regular", "thread_keeper", "curious_newbie")
LAUGH_PERSONAS = ("notice_regular", "thread_keeper", "lurker")
# 사고·범죄·피해를 다루는 사실 문장 끝에 웃음을 붙이면 안 된다
LAUGH_BLOCKING_WORDS = (
    "성폭력", "성범죄", "성폭행", "피해자", "사망", "살인", "자살", "붕괴",
    "재해", "참사", "감염", "학대", "폭행", "희생",
)  # fmt: skip

# 정답 문장 다듬기 규칙 (사용자 승인 + train 전수 점검에서 더한 글머리 기호)
LEADING_LIST_MARKER = re.compile(
    r"^(?:[□■◦○●·\-–*◇◆▶▷※ㅇㅁ∙•‧◎⚬◼ㆍ∘→]|[①-⑳❶-❿➀-➓]|\(\d{1,2}\)|\d{1,2}\)|[가-하]\.|\([가-하]\))\s*"
)
LEADING_CONNECTIVES = (
    "예를 들면", "예를 들어", "요컨대", "그리고", "그러나", "따라서", "일례로",
    "첫째", "둘째", "셋째", "즉", "또한", "한편", "다만", "하지만",
)  # fmt: skip
REFERRING_STARTS = (
    "앞에서", "이 중", "이중", "이를", "이에", "이러한", "이와", "이는", "양자",
    "그 중", "위와", "동 ", "이처럼", "이렇게", "그 결과", "그 후", "이후", "앞서",
)  # fmt: skip
# 받침 없는 글자 + '다' 중 용언인 낱말. 나머지(제도다·결과다)는 명사 + 서술격 조사로 본다
# shortcut: train 1,244문항에 나온 낱말만 넣었다. 데이터가 바뀌면 summary의 kept_endings를 다시 본다
PREDICATE_WORDS = ("크다", "다르다", "아니다")
# ㅂ 불규칙 형용사 끝 글자: 어렵다 → 어려움·어려워
B_IRREGULAR_SYLLABLES = "렵쉽깝롭럽겁덥춥맵"

HANGUL_START = 0xAC00
HANGUL_COUNT = 11172
FINAL_NONE, FINAL_N, FINAL_L, FINAL_M, FINAL_B, FINAL_SS = 0, 4, 8, 16, 17, 20
VOWEL_A, VOWEL_YA, VOWEL_O, VOWEL_EU = 0, 2, 8, 18
# 줄어드는 모음: ㅗ→ㅘ, ㅜ→ㅝ, ㅚ→ㅙ, ㅣ→ㅕ
CONTRACTED_VOWELS = {8: 9, 13: 14, 11: 10, 20: 6}
# 받침 없이 그대로 끝나는 모음: ㅏ·ㅐ·ㅓ·ㅔ·ㅕ·ㅖ (가 → 가, 서 → 서)
UNCHANGED_VOWELS = (0, 1, 4, 5, 6, 7)


# train·dev 파일과 summary.json을 out-dir에 쓰고 요약을 화면에 찍는다.
# 예: 로컬에서 sha256을 정할 때와 Colab 노트북 4절에서 부른다.
def main() -> None:
    arguments = _parse_arguments()
    prompt = community_inputs.load_prompt(arguments.prompt)
    context_by_id = _load_contexts()
    token_counter = AnswerTokenCounter()
    train_rows, excluded_rows = build_train_rows(prompt, context_by_id, token_counter)
    dev_rows = build_dev_rows(prompt, context_by_id, token_counter)
    summary = _write_outputs(arguments.out_dir, train_rows, excluded_rows, dev_rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


# 공용 1,658문항으로 학습 줄을 만든다. 돌려주는 값은 (학습 줄, 뺀 문항 id·이유)다.
# 예: 전항록·철민 배정 문항과 길이 한도를 넘는 문항은 빼고 이유를 남긴다.
def build_train_rows(
    prompt: dict, context_by_id: dict, token_counter
) -> tuple[list[dict], list[dict]]:
    questions = _load_train_questions()
    persona_rows = _load_checked_personas(TRAIN_PERSONAS, questions, prompt)
    train_rows, excluded_rows = [], []
    for question, persona_row in zip(questions, persona_rows):
        if not persona_row["scored"]:
            excluded_rows.append({"id": question["id"], "reason": "unscored_persona"})
            continue
        question_row = build_question_row(
            prompt, question, persona_row, context_by_id, token_counter
        )
        length_problem = find_length_problem(question_row)
        if length_problem:
            excluded_rows.append({"id": question["id"], "reason": length_problem})
            continue
        train_rows.append(question_row)
    return train_rows, excluded_rows


# dev 315문항으로 loss 파일 줄을 만든다. 한 줄도 빼지 않고, 길이 한도를 넘으면 ValueError다.
# 예: 전항록·철민 78문항은 answer_text를 그대로 넣는다(loss 계산에서 빠지는 줄이다).
def build_dev_rows(prompt: dict, context_by_id: dict, token_counter) -> list[dict]:
    questions = evaluation_questions("dev")
    assignment_path = community_inputs.ASSIGNMENTS["dev"]
    persona_rows = _load_checked_personas(assignment_path, questions, prompt)
    dev_rows = [
        build_question_row(prompt, question, persona_row, context_by_id, token_counter)
        for question, persona_row in zip(questions, persona_rows)
    ]
    for dev_row in dev_rows:
        length_problem = find_length_problem(dev_row)
        if length_problem:
            raise ValueError(
                f"{dev_row['id']}: dev는 315줄을 다 채워야 한다({length_problem})"
            )
    return dev_rows


# 문항 하나의 줄(id·페르소나·정답 출처·말투·토큰 수·messages·answer)을 만든다.
# 예: build_train_rows와 build_dev_rows가 문항마다 부른다.
def build_question_row(
    prompt: dict, question: dict, persona_row: dict, context_by_id: dict, token_counter
) -> dict:
    corpus_record = context_by_id[question["context_id"]]
    passages = [(corpus_record["doc_title"], corpus_record["context"])]
    persona = persona_row["persona"]
    messages = community_inputs.messages(
        prompt, persona, question["question"], passages
    )
    answer_parts = build_answer(
        corpus_record["context"], question["answer_text"], persona_row
    )
    input_tokens, answer_tokens = token_counter.count(messages, answer_parts["answer"])
    return {
        "id": question["id"],
        "persona": persona,
        "scored": persona_row["scored"],
        "answer_source": answer_parts["answer_source"],
        "tone": answer_parts["tone"],
        "fallback_reason": answer_parts["fallback_reason"],
        "input_tokens": input_tokens,
        "answer_tokens": answer_tokens,
        "messages": messages,
        "answer": answer_parts["answer"],
    }


# 정답 한 개와 그 출처·말투·대체 이유를 돌려준다. 문장을 못 쓰면 answer_text로 대체한다.
# 예: build_answer(지문, "추첨으로", {"persona": "lurker", "scored": True})
def build_answer(context: str, answer_text: str, persona_row: dict) -> dict:
    if not persona_row["scored"]:
        return _build_fallback_answer(answer_text, "unscored_persona", NO_CITATION)
    # 데이터에 정답 위치가 없어서, 조각이 여러 번 나오면 어느 문장이 정답인지 알 수 없다
    if context.count(answer_text) > 1:
        return _build_fallback_answer(answer_text, "ambiguous_location", CITATION)
    raw_sentence = find_answer_sentence(context, answer_text)
    sentence, reason = clean_answer_sentence(raw_sentence, answer_text)
    if sentence is None:
        return _build_fallback_answer(answer_text, reason, CITATION)
    answer, tone = apply_persona_tone(sentence, persona_row["persona"], answer_text)
    if answer is None:
        return _build_fallback_answer(answer_text, tone, CITATION)
    return {
        "answer_source": "sentence",
        "tone": tone,
        "fallback_reason": "",
        "answer": answer,
    }


# 길이 한도를 넘었으면 그 이유를, 아니면 빈 글자를 돌려준다.
# 예: 입력 3,600토큰이면 "input_tokens 3600 > 3584"
def find_length_problem(question_row: dict) -> str:
    input_tokens = question_row["input_tokens"]
    answer_tokens = question_row["answer_tokens"]
    if input_tokens > MAX_INPUT_TOKENS:
        return f"input_tokens {input_tokens} > {MAX_INPUT_TOKENS}"
    if answer_tokens > MAX_ANSWER_TOKENS:
        return f"answer_tokens {answer_tokens} > {MAX_ANSWER_TOKENS}"
    if input_tokens + answer_tokens > MAX_TOTAL_TOKENS:
        return f"total_tokens {input_tokens + answer_tokens} > {MAX_TOTAL_TOKENS}"
    return ""


# 지문 문장을 정답으로 쓸 수 있게 다듬는다. 돌려주는 값은 (문장, "") 또는 (None, 대체 이유)다.
# 예: "즉, 정당은 …있다." → ("정당은 …있다.", ""), "이 중 2건은 …" → (None, "referring_start")
def clean_answer_sentence(sentence: str, answer_text: str) -> tuple[str | None, str]:
    sentence = _strip_leading_connective(LEADING_LIST_MARKER.sub("", sentence))
    if not sentence or answer_text not in sentence:
        return None, "answer_not_in_sentence"
    if len(sentence) > MAX_SENTENCE_CHARS:
        return None, "too_long"
    if sentence.startswith(REFERRING_STARTS):
        return None, "referring_start"
    if is_broken_sentence(sentence):
        return None, "broken_sentence"
    return sentence, ""


# 다듬은 문장의 말끝을 페르소나 말투로 바꾸고 끝(마침표 또는 ㅋㅋ)·괄호·[S1]을 붙인다.
# 예: ("…선출하고 있다.", "notice_regular") → ("…선출하고 있어ㅋㅋ [S1]", "banmal"). 끝이 한글이 아니면 (None, 이유)
def apply_persona_tone(
    sentence: str, persona: str, answer_text: str
) -> tuple[str | None, str]:
    body, parentheses = split_trailing_parentheses(_strip_final_period(sentence))
    if not body or not is_hangul_syllable(body[-1]):
        return None, "not_korean_ending"
    ending = "ㅋㅋ" if _can_add_laugh(persona, sentence) else "."
    converted_body, tone = convert_body_ending(body, persona in BANMAL_PERSONAS)
    answer = _join_answer(converted_body, ending, parentheses)
    # 정답 조각이 문장 끝 서술어까지 걸치면 말끝을 바꾸지 않는다. 조각은 글자 그대로 남겨야 한다
    if answer_text not in answer:
        return _join_answer(body, ending, parentheses), "kept"
    return answer, tone


# 괄호를 뗀 몸통의 말끝을 바꾼다. 돌려주는 값은 (몸통, "eum"·"banmal"·"kept")다.
# 예: ("…조직하였다", True) → ("…조직했어", "banmal"), ("…확충하여야 함", False) → (그대로, "kept")
def convert_body_ending(body: str, is_banmal: bool) -> tuple[str, str]:
    converted_body = convert_da_ending(body, is_banmal)
    if converted_body is None and is_banmal:
        converted_body = convert_eum_to_banmal(body)
    if converted_body is None:
        return body, "kept"
    if is_banmal:
        return _shorten_past_ending(converted_body), "banmal"
    return converted_body, "eum"


# '다'로 끝나는 몸통을 ~임 또는 반말로 바꾼다. 못 바꾸면 None이다.
# 예: ("있다", False) → "있음", ("된다", True) → "돼", ("제도다", True) → "제도야"
def convert_da_ending(body: str, is_banmal: bool) -> str | None:
    body = (
        body[:-3] + "가진다" if body.endswith("갖는다") else body
    )  # 갖다 = 가지다의 준말
    if len(body) < 2 or not body.endswith("다"):
        return None
    if body.endswith(PREDICATE_WORDS):
        return _convert_predicate_word(body, is_banmal)
    if body.endswith("이다"):
        # 명사 없이 "이다"만 남은 몸통은 바꿀 것이 없다
        return _to_copula(body[:-2], is_banmal) if len(body) > 2 else None
    if not is_hangul_syllable(body[-2]):
        return None
    if body.endswith("니다"):
        return _convert_formal_ending(body, is_banmal)
    return _convert_plain_da_ending(body, is_banmal)


# 이미 ~음으로 끝난 몸통을 반말로 바꾼다. ㅁ 받침으로 끝나지 않으면 None이다.
# 예: "있음" → "있어", "함" → "해", "됨" → "돼", "기관임" → "기관이야", "보임" → "보여"
def convert_eum_to_banmal(body: str) -> str | None:
    last_syllable = body[-1]
    if (
        not is_hangul_syllable(last_syllable)
        or _split_syllable(last_syllable)[2] != FINAL_M
    ):
        return None
    if body.endswith("보임"):
        return body[:-1] + "여"
    if last_syllable == "임":
        return _to_copula(body[:-1], is_banmal=True)
    if last_syllable == "음":
        return attach_eo_ending(body[:-1])
    return attach_eo_ending(body[:-1] + _drop_final(last_syllable))


# 어간에 반말 어미 -아/-어를 붙이고 모음을 줄인다.
# 예: "보이" → "보여", "크" → "커", "다르" → "달라", "하" → "해", "있" → "있어", "했" → "했어"
def attach_eo_ending(stem: str) -> str:
    initial, vowel, final = _split_syllable(stem[-1])
    if final:
        # 과거 ㅆ 뒤는 늘 -어다: 않았어, 했어
        is_bright = vowel in (VOWEL_A, VOWEL_YA, VOWEL_O) and final != FINAL_SS
        return stem + ("아" if is_bright else "어")
    if stem[-1] == "하":
        return stem[:-1] + "해"
    if stem[-1] == "르" and len(stem) >= 2 and not stem.endswith("따르"):
        return _attach_reu_irregular(stem)
    if vowel == VOWEL_EU:
        return _attach_eu_dropping(stem)
    if vowel in CONTRACTED_VOWELS:
        return stem[:-1] + _join_syllable(initial, CONTRACTED_VOWELS[vowel], FINAL_NONE)
    if vowel in UNCHANGED_VOWELS:
        return stem
    return stem + "어"


# 끝에 붙은 괄호 묶음(중첩 포함)을 떼어 (몸통, 괄호들)로 돌려준다. 괄호가 없으면 괄호들은 빈 글자다.
# 예: "…점이다(MacKenzie and MacLeod 2008, 14)" → ("…점이다", "(MacKenzie and MacLeod 2008, 14)")
def split_trailing_parentheses(body: str) -> tuple[str, str]:
    parentheses = ""
    while body.endswith(")"):
        open_position = _find_matching_open_parenthesis(body)
        if open_position <= 0:
            break
        parentheses = body[open_position:] + (" " + parentheses if parentheses else "")
        body = body[:open_position].rstrip()
    return body, parentheses


# 문장이 중간에 잘렸는지 본다. 괄호·따옴표 짝이 안 맞거나 "3." 같은 번호로 시작하면 참이다.
# 예: 숫자 뒤 마침표("2.5")나 약어 뒤에서 문장이 잘렸을 때.
def is_broken_sentence(sentence: str) -> bool:
    is_unbalanced = sentence.count("(") != sentence.count(")") or sentence.count(
        "“"
    ) != sentence.count("”")
    return is_unbalanced or bool(re.match(r"^\d{1,2}\.", sentence))


# 글자 하나가 완성형 한글 음절인지 본다.
# 예: is_hangul_syllable("다") → True, is_hangul_syllable(")") → False
def is_hangul_syllable(character: str) -> bool:
    return 0 <= ord(character) - HANGUL_START < HANGUL_COUNT


# 팀 토크나이저와 채팅 템플릿으로 입력과 정답 span의 토큰 수를 센다. 학습 코드의 to_example과 같은 계산이다.
# 예: main이 하나 만들어 문항마다 count를 부른다. 테스트에서는 가짜 세기 객체로 바꿔 끼운다.
class AnswerTokenCounter:
    # 팀 토크나이저(sha256 확인)와 채팅 템플릿을 올린다. 저장소 루트에서 만든다.
    # 예: main이 한 번 만들고 문항마다 count를 부른다.
    def __init__(self):
        self.inputs = Inputs()

    # 입력 토큰 수와 정답 span(정답 + <|im_end|>·줄바꿈) 토큰 수를 돌려준다. 입력이 앞부분이 아니면 ValueError다.
    # 예: count(messages, "…있음. [S1]") → (655, 31)
    def count(self, messages: list[dict], answer: str) -> tuple[int, int]:
        answer_message = {"role": "assistant", "content": answer}
        prompt_text = self.inputs.chat.render(
            messages=messages, add_generation_prompt=True, enable_thinking=False
        )
        full_text = self.inputs.chat.render(
            messages=[*messages, answer_message],
            add_generation_prompt=False,
            enable_thinking=False,
        )
        prompt_ids = self.inputs.tokenizer.encode(
            prompt_text, add_special_tokens=False
        ).ids
        full_ids = self.inputs.tokenizer.encode(full_text, add_special_tokens=False).ids
        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError("채팅 템플릿이 정답 앞부분을 입력과 다르게 그렸다")
        return len(prompt_ids), len(full_ids) - len(prompt_ids)


# 명령줄 인자를 읽는다.
# 예: main이 맨 처음 부른다.
def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--prompt",
        default=community_inputs.PROMPT,
        help="community.yaml v5. Windows에서는 LF 사본 경로",
    )
    return parser.parse_args()


# 지문을 context_id로 찾게 읽는다.
# 예: main이 한 번 읽어 문항마다 지문을 꺼낸다.
def _load_contexts() -> dict:
    return {
        corpus_record["context_id"]: corpus_record
        for corpus_record in read_rows(DATA / "corpus.jsonl")
    }


# 공용 1,658문항을 id 목록 순서대로 train 문항 줄로 읽는다.
# 예: build_train_rows가 처음에 부른다.
def _load_train_questions() -> list[dict]:
    question_by_id = {
        question["id"]: question
        for question in read_rows(DATA / "train_candidates.jsonl")
    }
    return [question_by_id[id_record["id"]] for id_record in read_rows(SHARED_SFT_IDS)]


# 페르소나 배정 명단을 읽고, 팀 배정 규칙(community_inputs.assign)으로 다시 만든 것과 같은지 본다. 다르면 ValueError다.
# 예: 명단 파일이 바뀌었거나 문항 순서가 어긋났을 때 멈춘다.
def _load_checked_personas(
    path: Path, questions: list[dict], prompt: dict
) -> list[dict]:
    question_ids = [question["id"] for question in questions]
    persona_rows = read_rows(path)
    if persona_rows != community_inputs.assign(question_ids, list(prompt["personas"])):
        raise ValueError(f"{path}가 배정 규칙으로 다시 만든 결과와 다르다")
    return persona_rows


# 문장을 쓰지 못한 문항의 정답(answer_text + 붙일 인용)을 만든다.
# 예: 앞 내용을 가리키는 말로 시작하는 문장이면 "미디어바우처 제도를 도입 [S1]"
def _build_fallback_answer(answer_text: str, reason: str, citation: str) -> dict:
    return {
        "answer_source": "answer_text",
        "tone": "none",
        "fallback_reason": reason,
        "answer": answer_text + citation,
    }


# 앞머리 접속어 하나를 쉼표·공백과 함께 뗀다.
# 예: "즉, 정당은 …" → "정당은 …"
def _strip_leading_connective(sentence: str) -> str:
    for connective in LEADING_CONNECTIVES:
        if sentence.startswith((connective + ",", connective + " ")):
            return sentence[len(connective) :].lstrip(", ")
    return sentence


# 끝 공백과 마침표 하나를 뗀다.
# 예: "…있다. " → "…있다"
def _strip_final_period(sentence: str) -> str:
    return sentence.rstrip().removesuffix(".")


# 웃음(ㅋㅋ)을 붙일 페르소나이고 문장에 사고·피해 낱말이 없는지 본다.
# 예: lurker가 "…사망자가 늘었다"를 말할 때는 ㅋㅋ 대신 마침표를 쓴다.
def _can_add_laugh(persona: str, sentence: str) -> bool:
    if persona not in LAUGH_PERSONAS:
        return False
    return not any(word in sentence for word in LAUGH_BLOCKING_WORDS)


# 몸통·끝·괄호·[S1]을 이어 정답 한 줄을 만든다.
# 예: ("…있어", "ㅋㅋ", "(정당법 제4조)") → "…있어ㅋㅋ (정당법 제4조) [S1]"
def _join_answer(body: str, ending: str, parentheses: str) -> str:
    parentheses_part = " " + parentheses if parentheses else ""
    return f"{body}{ending}{parentheses_part}{CITATION}"


# 크다·다르다·아니다처럼 받침 없는 용언 끝을 바꾼다.
# 예: ("다르다", False) → "다름", ("다르다", True) → "달라", ("아니다", True) → "아니야"
def _convert_predicate_word(body: str, is_banmal: bool) -> str:
    if not is_banmal:
        return body[:-2] + _with_final(body[-2], FINAL_M)
    if body.endswith("아니다"):
        return body[:-3] + "아니야"
    return attach_eo_ending(body[:-1])


# '…습니다·…ㅂ니다'를 바꾼다. 앞 글자가 ㅂ 받침이 아니면 그대로 둔다(None).
# 예: ("있습니다", True) → "있어", ("합니다", False) → "함", ("입니다", True) → "이야"
def _convert_formal_ending(body: str, is_banmal: bool) -> str | None:
    if body.endswith("습니다"):
        return attach_eo_ending(body[:-3]) if is_banmal else body[:-3] + "음"
    if len(body) < 3 or not is_hangul_syllable(body[-3]):
        return None
    if _split_syllable(body[-3])[2] != FINAL_B:
        return None
    if not is_banmal:
        return body[:-3] + _with_final(body[-3], FINAL_M)
    stem = body[:-3] + _drop_final(body[-3])
    # "기관입니다" → 기관이야. 명사 없이 "입니다"만 있으면 바꾸지 않는다
    if stem.endswith("이"):
        return _to_copula(stem[:-1], is_banmal=True) if len(stem) > 1 else None
    return attach_eo_ending(stem)


# '…ㄴ다·…는다·…았다'처럼 받침에 따라 갈리는 '다' 끝을 바꾼다.
# 예: ("어렵다", True) → "어려워", ("받는다", False) → "받음", ("보인다", True) → "보여", ("제도다", False) → "제도임"
def _convert_plain_da_ending(body: str, is_banmal: bool) -> str:
    last_syllable = body[-2]
    final = _split_syllable(last_syllable)[2]
    if final == FINAL_B and last_syllable in B_IRREGULAR_SYLLABLES:
        return body[:-2] + _drop_final(last_syllable) + ("워" if is_banmal else "움")
    if body.endswith("는다"):
        return attach_eo_ending(body[:-2]) if is_banmal else body[:-2] + "음"
    if final == FINAL_N:
        stem = body[:-2] + _drop_final(last_syllable)
        return (
            attach_eo_ending(stem)
            if is_banmal
            else body[:-2] + _with_final(last_syllable, FINAL_M)
        )
    if final == FINAL_NONE and last_syllable not in "하되":
        # 받침 없는 명사 + 다(이 생략): 제도다, 결과다
        return _to_copula(body[:-1], is_banmal)
    if final == FINAL_NONE:
        return (
            attach_eo_ending(body[:-1])
            if is_banmal
            else body[:-2] + _with_final(last_syllable, FINAL_M)
        )
    return attach_eo_ending(body[:-1]) if is_banmal else body[:-1] + "음"


# 명사 뒤에 서술격 조사를 ~임 또는 반말로 붙인다. 명사가 숫자·영문으로 끝나면 '이야'를 쓴다.
# 예: ("기관", True) → "기관이야", ("제도", True) → "제도야", ("제도", False) → "제도임"
def _to_copula(noun: str, is_banmal: bool) -> str:
    if not is_banmal:
        return noun + "임"
    last_character = noun[-1]
    has_final = (
        not is_hangul_syllable(last_character)
        or _split_syllable(last_character)[2] != FINAL_NONE
    )
    return noun + ("이야" if has_final else "야")


# 반말에서 '하였어·되었어'를 '했어·됐어'로 줄인다.
# 예: "조직하였어" → "조직했어"
def _shorten_past_ending(body: str) -> str:
    return re.sub(r"하였어$", "했어", re.sub(r"되었어$", "됐어", body))


# 르 불규칙 어간에 -아/-어를 붙인다.
# 예: "다르" → "달라", "부르" → "불러"
def _attach_reu_irregular(stem: str) -> str:
    previous_initial, previous_vowel, _ = _split_syllable(stem[-2])
    previous_with_l = _join_syllable(previous_initial, previous_vowel, FINAL_L)
    return (
        stem[:-2]
        + previous_with_l
        + ("라" if previous_vowel in (VOWEL_A, VOWEL_O) else "러")
    )


# ㅡ로 끝나는 어간의 ㅡ를 떨어뜨리고 -아/-어를 붙인다.
# 예: "크" → "커", "바쁘" → "바빠"
def _attach_eu_dropping(stem: str) -> str:
    initial = _split_syllable(stem[-1])[0]
    is_bright = (
        len(stem) >= 2
        and is_hangul_syllable(stem[-2])
        and _split_syllable(stem[-2])[1] in (VOWEL_A, VOWEL_O)
    )
    vowel = VOWEL_A if is_bright else 4  # 4 = ㅓ
    return stem[:-1] + _join_syllable(initial, vowel, FINAL_NONE)


# 끝 ')'와 짝인 '('의 위치를 돌려준다. 짝이 없으면 -1이다.
# 예: "가(나(다))" → 1
def _find_matching_open_parenthesis(body: str) -> int:
    depth = 0
    for position in range(len(body) - 1, -1, -1):
        depth += {")": 1, "(": -1}.get(body[position], 0)
        if depth == 0:
            return position
    return -1


# 한글 음절을 (초성, 중성, 종성) 번호로 나눈다.
# 예: "한" → (18, 0, 4)
def _split_syllable(character: str) -> tuple[int, int, int]:
    code = ord(character) - HANGUL_START
    return code // 588, code // 28 % 21, code % 28


# (초성, 중성, 종성) 번호로 한글 음절을 만든다.
# 예: (18, 0, 16) → "함"
def _join_syllable(initial: int, vowel: int, final: int) -> str:
    return chr(HANGUL_START + initial * 588 + vowel * 28 + final)


# 음절의 받침을 뗀다.
# 예: "된" → "되"
def _drop_final(character: str) -> str:
    initial, vowel, _ = _split_syllable(character)
    return _join_syllable(initial, vowel, FINAL_NONE)


# 음절의 받침을 바꾼다.
# 예: ("된", ㅁ) → "됨"
def _with_final(character: str, final: int) -> str:
    initial, vowel, _ = _split_syllable(character)
    return _join_syllable(initial, vowel, final)


# 파일들을 쓰고 summary.json 내용을 돌려준다.
# 예: main이 마지막에 부른다.
def _write_outputs(
    out_dir: Path,
    train_rows: list[dict],
    excluded_rows: list[dict],
    dev_rows: list[dict],
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path, dev_path = out_dir / "train.jsonl", out_dir / "dev.jsonl"
    community_inputs.write_jsonl(train_path, train_rows)
    community_inputs.write_jsonl(dev_path, dev_rows)
    summary = build_summary(train_rows, excluded_rows, dev_rows)
    summary["files"] = {
        "train_sha256": community_inputs.sha256(train_path),
        "dev_sha256": community_inputs.sha256(dev_path),
    }
    summary_text = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    (out_dir / "summary.json").write_text(summary_text, encoding="utf-8", newline="\n")
    return summary


# 학습·dev 줄과 뺀 문항으로 summary.json 내용을 만든다(파일 sha256은 쓴 뒤에 더한다).
# 예: 스펙 3절에 적을 수(뺀 수·대체 수·말투별 수·토큰 최대)를 한곳에 모은다.
def build_summary(
    train_rows: list[dict], excluded_rows: list[dict], dev_rows: list[dict]
) -> dict:
    scored_dev_rows = [dev_row for dev_row in dev_rows if dev_row["scored"]]
    return {
        "train": {
            "questions": len(train_rows) + len(excluded_rows),
            "kept": len(train_rows),
            "excluded": dict(
                Counter(_to_reason_kind(row["reason"]) for row in excluded_rows)
            ),
            "excluded_length_ids": [
                row for row in excluded_rows if row["reason"] != "unscored_persona"
            ],
            **_count_answer_kinds(train_rows),
        },
        "dev": {
            "questions": len(dev_rows),
            "scored": len(scored_dev_rows),
            **_count_answer_kinds(scored_dev_rows),
        },
        "sources": _build_source_hashes(),
    }


# 줄들을 정답 출처·대체 이유·말투·페르소나별로 세고 토큰 최대·평균과 바꾸지 못한 말끝을 붙인다.
# 예: build_summary가 train과 dev 채점 대상에 한 번씩 부른다.
def _count_answer_kinds(question_rows: list[dict]) -> dict:
    kept_rows = [row for row in question_rows if row["tone"] == "kept"]
    return {
        "answer_source": dict(Counter(row["answer_source"] for row in question_rows)),
        "fallback_reason": dict(
            Counter(
                row["fallback_reason"]
                for row in question_rows
                if row["fallback_reason"]
            )
        ),
        "tone": dict(Counter(row["tone"] for row in question_rows)),
        "persona": dict(Counter(row["persona"] for row in question_rows)),
        "laugh": sum("ㅋㅋ" in row["answer"] for row in question_rows),
        "input_tokens_max": max(row["input_tokens"] for row in question_rows),
        "answer_tokens_max": max(row["answer_tokens"] for row in question_rows),
        "answer_tokens_mean": round(
            sum(row["answer_tokens"] for row in question_rows) / len(question_rows), 1
        ),
        # 규칙에 걸리지 않고 그대로 남은 말끝(끝 두 글자). 규칙을 다시 볼 때 쓴다
        "kept_endings": dict(
            Counter(_find_body_ending(row["answer"]) for row in kept_rows).most_common(
                15
            )
        ),
    }


# 정답에서 끝(마침표·ㅋㅋ·괄호·[S1])을 빼고 말끝 두 글자를 돌려준다.
# 예: "…확충하여야 함. [S1]" → "야 함"
def _find_body_ending(answer: str) -> str:
    body = answer.removesuffix(CITATION)
    body = split_trailing_parentheses(body)[0].removesuffix("ㅋㅋ").removesuffix(".")
    return body[-2:]


# 길이 초과 이유를 종류만 남긴다.
# 예: "input_tokens 3600 > 3584" → "input_tokens"
def _to_reason_kind(reason: str) -> str:
    return reason.split(" ")[0]


# 이 파일을 만든 재료(지시문, 배정 명단, 코드 커밋)의 sha256을 모은다.
# 예: Colab에서 다시 만든 파일이 로컬과 같은 재료로 만들어졌는지 볼 때.
def _build_source_hashes() -> dict:
    return {
        "prompt_sha256": community_inputs.PROMPT_SHA256,
        "train_personas_sha256": _hash_file(TRAIN_PERSONAS),
        "dev_personas_sha256": _hash_file(community_inputs.ASSIGNMENTS["dev"]),
        "code_revision": _find_git_revision(),
    }


# 파일의 sha256을 돌려준다.
# 예: 배정 명단 sha256을 summary에 남길 때.
def _hash_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# 지금 코드의 git 커밋 SHA를 돌려준다. git이 없으면 None이다.
# 예: summary에 어떤 코드로 만들었는지 남길 때.
def _find_git_revision() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


if __name__ == "__main__":
    main()
