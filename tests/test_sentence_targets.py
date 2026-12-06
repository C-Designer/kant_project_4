"""문장 단위 정답(팀원 2) 학습·loss 파일 만들기 테스트. 토큰 세기는 가짜로 바꿔 끼운다.
Windows에서는 python -X utf8 -m pytest로 돌린다(팀 데이터 파일을 UTF-8로 읽는다)."""

import importlib
import subprocess
from collections import Counter

import pytest

from research.evaluation import community_inputs

builder = importlib.import_module(
    "research.experiments.jeongro.261204-sentence-target-1658.build_sentence_targets"
)


# 페르소나 수만 맞추는 가짜 토큰 세기. 모든 문항에 같은 토큰 수를 돌려준다.
# 예: 실제 토크나이저 없이 train·dev 줄 만들기를 확인할 때.
class FakeTokenCounter:
    # 입력·정답 토큰 수를 정해 둔다.
    # 예: FakeTokenCounter(input_tokens=4000)이면 모든 문항이 입력 한도를 넘는다.
    def __init__(self, input_tokens: int = 700, answer_tokens: int = 40):
        self.input_tokens = input_tokens
        self.answer_tokens = answer_tokens

    # 정해 둔 토큰 수를 돌려준다.
    # 예: build_question_row가 문항마다 부른다.
    def count(self, messages: list[dict], answer: str) -> tuple[int, int]:
        return self.input_tokens, self.answer_tokens


# 줄 끝이 LF인 community.yaml v5를 git 기록에서 읽어 올린다. Windows 작업 트리는 CRLF라 sha가 다르다.
# 예: build_train_rows·build_dev_rows 테스트가 같이 쓴다.
@pytest.fixture(scope="module")
def prompt(tmp_path_factory) -> dict:
    prompt_path = tmp_path_factory.mktemp("prompt") / "community-v5.yaml"
    prompt_path.write_bytes(
        subprocess.check_output(["git", "show", "HEAD:prompts/community.yaml"])
    )
    return community_inputs.load_prompt(prompt_path)


# ---------------------------------------------------------------- 문장 다듬기


def test_leading_bullet_and_connective_are_removed_from_sentence():
    sentence = "□ 즉, 정당은 국고보조금을 받을 수 있다."

    cleaned_sentence, reason = builder.clean_answer_sentence(sentence, "국고보조금")

    assert cleaned_sentence == "정당은 국고보조금을 받을 수 있다."
    assert reason == ""


def test_sentence_starting_with_referring_word_falls_back():
    sentence = "이 중 2건은 미디어바우처 제도를 도입할 것을 제안한다."

    cleaned_sentence, reason = builder.clean_answer_sentence(sentence, "미디어바우처")

    assert cleaned_sentence is None
    assert reason == "referring_start"


def test_sentence_longer_than_200_characters_falls_back():
    sentence = "가" * 195 + " 추첨으로 뽑았다."

    cleaned_sentence, reason = builder.clean_answer_sentence(sentence, "추첨으로")

    assert cleaned_sentence is None
    assert reason == "too_long"


def test_sentence_with_unbalanced_parenthesis_falls_back():
    sentence = "의안은 본회의에 보고된다(국회법 제81조."

    cleaned_sentence, reason = builder.clean_answer_sentence(sentence, "본회의에")

    assert cleaned_sentence is None
    assert reason == "broken_sentence"


# ---------------------------------------------------------------- 말끝 바꾸기


@pytest.mark.parametrize(
    ("body", "eum_body"),
    [
        ("활용할 수 있다", "활용할 수 있음"),
        ("선출한다", "선출함"),
        ("회부된다", "회부됨"),
        ("조직하였다", "조직하였음"),
        ("믿는 것이다", "믿는 것임"),
        ("같은 뜻이 아니다", "같은 뜻이 아님"),
        ("중요한 제도다", "중요한 제도임"),
        ("판단이 어렵다", "판단이 어려움"),
        ("권한을 받는다", "권한을 받음"),
        ("권한을 갖는다", "권한을 가짐"),
        ("효력이 있습니다", "효력이 있음"),
        ("보고합니다", "보고함"),
    ],
)
def test_da_ending_becomes_eum_style(body, eum_body):
    converted_body, tone = builder.convert_body_ending(body, is_banmal=False)

    assert (converted_body, tone) == (eum_body, "eum")


@pytest.mark.parametrize(
    ("body", "banmal_body"),
    [
        ("활용할 수 있다", "활용할 수 있어"),
        ("선출한다", "선출해"),
        ("회부된다", "회부돼"),
        ("조직하였다", "조직했어"),
        ("폐기되었다", "폐기됐어"),
        ("믿는 것이다", "믿는 것이야"),
        ("중요한 제도다", "중요한 제도야"),
        ("같은 뜻이 아니다", "같은 뜻이 아니야"),
        ("법 개정이 필요하다", "법 개정이 필요해"),
        ("차이가 보인다", "차이가 보여"),
        ("절차가 이루어진다", "절차가 이루어져"),
        ("기준이 다르다", "기준이 달라"),
        ("판단이 어렵다", "판단이 어려워"),
        ("권한을 갖는다", "권한을 가져"),
        ("효력이 있습니다", "효력이 있어"),
        ("보고합니다", "보고해"),
        ("담당 기관입니다", "담당 기관이야"),
    ],
)
def test_da_ending_becomes_banmal(body, banmal_body):
    converted_body, tone = builder.convert_body_ending(body, is_banmal=True)

    assert (converted_body, tone) == (banmal_body, "banmal")


@pytest.mark.parametrize(
    ("body", "banmal_body"),
    [
        ("입법필요성이 있음", "입법필요성이 있어"),
        ("인력을 확충하여야 함", "인력을 확충하여야 해"),
        ("대통령을 선출하게 됨", "대통령을 선출하게 돼"),
        ("소관 기관임", "소관 기관이야"),
        ("차이가 보임", "차이가 보여"),
    ],
)
def test_eum_ending_becomes_banmal_for_banmal_persona(body, banmal_body):
    converted_body, tone = builder.convert_body_ending(body, is_banmal=True)

    assert (converted_body, tone) == (banmal_body, "banmal")


def test_noun_ending_is_kept():
    converted_body, tone = builder.convert_body_ending("공포할 계획", is_banmal=True)

    assert (converted_body, tone) == ("공포할 계획", "kept")


# ---------------------------------------------------------------- 페르소나 말투


def test_banmal_persona_with_laugh_gets_banmal_laugh_and_citation():
    sentence = "일본은 300명은 지역구에서 선출하고 있다."

    answer, tone = builder.apply_persona_tone(sentence, "notice_regular", "지역구에서")

    assert answer == "일본은 300명은 지역구에서 선출하고 있어ㅋㅋ [S1]"
    assert tone == "banmal"


def test_eum_persona_without_laugh_gets_period_and_citation():
    sentence = "선거가 없는 해에는 선거자금으로 활용할 수 있다."

    answer, tone = builder.apply_persona_tone(sentence, "source_regular", "선거자금")

    assert answer == "선거가 없는 해에는 선거자금으로 활용할 수 있음. [S1]"
    assert tone == "eum"


def test_laugh_is_not_added_to_sentence_about_victims():
    sentence = "미성년 피해자의 반복진술로 인한 2차 피해를 방지할 수 있다."

    answer, _ = builder.apply_persona_tone(sentence, "lurker", "반복진술")

    assert answer == "미성년 피해자의 반복진술로 인한 2차 피해를 방지할 수 있음. [S1]"


def test_trailing_citation_parentheses_are_reattached_after_ending():
    sentence = "거절할 수 있다는 점이다(MacKenzie and MacLeod 2008, 14)."

    answer, tone = builder.apply_persona_tone(sentence, "source_regular", "거절할")

    assert answer == "거절할 수 있다는 점임. (MacKenzie and MacLeod 2008, 14) [S1]"
    assert tone == "eum"


def test_ending_is_kept_when_answer_fragment_includes_predicate():
    sentence = "독일은 노동법원을 통한 해고분쟁해소방식을 취하고 있다."
    answer_text = "해고분쟁해소방식을 취하고 있다"

    answer, tone = builder.apply_persona_tone(sentence, "thread_keeper", answer_text)

    assert answer == "독일은 노동법원을 통한 해고분쟁해소방식을 취하고 있다ㅋㅋ [S1]"
    assert tone == "kept"


def test_sentence_not_ending_in_korean_cannot_get_tone():
    answer, reason = builder.apply_persona_tone(
        "정당 수는 2016년 기준 12,", "lurker", "정당"
    )

    assert answer is None
    assert reason == "not_korean_ending"


# ---------------------------------------------------------------- 정답 한 개


def test_unscored_persona_answer_is_answer_text_without_citation():
    persona_row = {"persona": "dry_joker", "scored": False}

    answer_parts = builder.build_answer("지문", "추첨으로", persona_row)

    assert answer_parts["answer"] == "추첨으로"
    assert (answer_parts["answer_source"], answer_parts["tone"]) == (
        "answer_text",
        "none",
    )


def test_answer_text_found_twice_in_context_falls_back_because_location_is_unknown():
    context = "여당은 등록을 요구한다. 야당은 등록을 거부한다."
    persona_row = {"persona": "lurker", "scored": True}

    answer_parts = builder.build_answer(context, "등록을", persona_row)

    assert answer_parts["answer"] == "등록을 [S1]"
    assert answer_parts["fallback_reason"] == "ambiguous_location"


def test_leading_hollow_bullet_is_removed_from_sentence():
    cleaned_sentence, _ = builder.clean_answer_sentence(
        "⚬ 2016년에 정당법이 개정되었다.", "정당법"
    )

    assert cleaned_sentence == "2016년에 정당법이 개정되었다."


def test_answer_text_missing_from_context_falls_back_with_citation():
    persona_row = {"persona": "lurker", "scored": True}

    answer_parts = builder.build_answer(
        "다른 내용뿐인 지문이다.", "추첨으로", persona_row
    )

    assert answer_parts["answer"] == "추첨으로 [S1]"
    assert answer_parts["fallback_reason"] == "answer_not_in_sentence"


@pytest.mark.parametrize(
    ("input_tokens", "answer_tokens", "problem_kind"),
    [
        (3584, 512, ""),
        (3585, 10, "input_tokens"),
        (100, 513, "answer_tokens"),
    ],
)
def test_length_problem_names_the_limit_that_was_crossed(
    input_tokens, answer_tokens, problem_kind
):
    question_row = {"input_tokens": input_tokens, "answer_tokens": answer_tokens}

    length_problem = builder.find_length_problem(question_row)

    assert length_problem.split(" ")[0] == problem_kind


# ---------------------------------------------------------------- train·dev 파일


def test_train_rows_keep_only_scored_questions_with_system_user_messages(prompt):
    context_by_id = builder._load_contexts()

    train_rows, excluded_rows = builder.build_train_rows(
        prompt, context_by_id, FakeTokenCounter()
    )

    assert len(train_rows) + len(excluded_rows) == 1658
    assert Counter(row["reason"] for row in excluded_rows) == {"unscored_persona": 414}
    assert all(train_row["scored"] for train_row in train_rows)
    first_roles = [message["role"] for message in train_rows[0]["messages"]]
    assert first_roles == ["system", "user"]
    assert all(train_row["answer"].endswith(" [S1]") for train_row in train_rows)


def test_train_rows_over_input_limit_are_excluded_with_reason(prompt):
    context_by_id = builder._load_contexts()

    train_rows, excluded_rows = builder.build_train_rows(
        prompt, context_by_id, FakeTokenCounter(input_tokens=4000)
    )

    reasons = Counter(row["reason"].split(" ")[0] for row in excluded_rows)
    assert train_rows == []
    assert reasons == {"unscored_persona": 414, "input_tokens": 1244}


def test_dev_rows_keep_all_315_questions_and_unscored_answer_text(prompt):
    context_by_id = builder._load_contexts()

    dev_rows = builder.build_dev_rows(prompt, context_by_id, FakeTokenCounter())

    unscored_rows = [dev_row for dev_row in dev_rows if not dev_row["scored"]]
    assert len(dev_rows) == 315
    assert len(unscored_rows) == 78
    assert all(row["tone"] == "none" for row in unscored_rows)
    assert all(not row["answer"].endswith(" [S1]") for row in unscored_rows)


def test_dev_rows_stop_when_a_question_crosses_the_limit(prompt):
    context_by_id = builder._load_contexts()

    with pytest.raises(ValueError, match="315줄"):
        builder.build_dev_rows(
            prompt, context_by_id, FakeTokenCounter(answer_tokens=600)
        )
