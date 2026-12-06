"""문장 단위 정답 학습 코드 검사: 학습 예시의 정답 가림·정답 위치·길이 멈춤, train.jsonl 점검, 생성 종료 점검 문항.
transformers 없이 돌도록 Qwen3 채팅 템플릿을 흉내 낸 가짜 토크나이저를 쓴다. Windows는 python -X utf8로 돌린다."""

import importlib
import json
from pathlib import Path

import pytest

from scripts.freeze_splits import read_rows

# 실험 폴더 이름에 하이픈이 있어 import 문으로는 부를 수 없다
train_sentence_target = importlib.import_module(
    "research.experiments.jeongro.261204-sentence-target-1658.train_sentence_target"
)
TRAIN_PERSONAS = Path("research/training/community-personas.jsonl")
# Qwen3 템플릿이 thinking을 끈 정답 앞에 그리는 글
ASSISTANT_START = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
ANSWER = "선거가 없는 해에는 활용할 수 있음. [S1]"


# ---------------------------------------------------------------- 학습 예시


# 입력 토큰은 모두 -100으로 가리고, 정답과 끝 토큰(<|im_end|> 줄바꿈)만 학습 대상으로 남긴다.
# 예: 문장 정답 한 줄을 학습 예시로 바꿨을 때.
def test_to_example_trains_only_answer_and_end_token():
    tokenizer = FakeQwenTokenizer()
    train_row = build_question_row("train:56698")
    prompt_length = len(tokenizer.render_prompt(train_row["messages"]))

    example = train_sentence_target.to_example(tokenizer, train_row)

    assert example["labels"][:prompt_length] == [-100] * prompt_length
    answer_labels = example["labels"][prompt_length:]
    assert tokenizer.decode(answer_labels) == ANSWER + "<|im_end|>\n"
    assert example["input_ids"][prompt_length:] == answer_labels
    assert len(example["attention_mask"]) == len(example["input_ids"])


# 입력만 그린 글이 정답까지 그린 글의 앞부분이 아니면 맞춰 쓰지 않고 멈춘다.
# 예: 채팅 템플릿이 정답 앞의 생각 칸을 입력과 다르게 그릴 때.
def test_to_example_stops_when_prompt_is_not_start_of_full_text():
    train_row = build_question_row("train:56698")

    with pytest.raises(ValueError, match="정답 위치"):
        train_sentence_target.to_example(ThinkingDroppingTokenizer(), train_row)


# 입력이 3,584토큰을 넘으면 자르지 않고 멈춘다.
# 예: 지문이 아주 긴 문항이 train.jsonl에 들어왔을 때.
def test_to_example_stops_without_cutting_when_input_is_too_long():
    train_row = build_question_row("train:56698")
    train_row["messages"][1]["content"] = "가" * 3584

    with pytest.raises(ValueError, match="한도"):
        train_sentence_target.to_example(FakeQwenTokenizer(), train_row)


# 정답이 끝 토큰까지 512토큰을 넘으면 자르지 않고 멈춘다.
# 예: 조각 대신 넣은 answer_text가 너무 길 때.
def test_to_example_stops_without_cutting_when_answer_is_too_long():
    train_row = build_question_row("train:56698", answer="가" * 600)

    with pytest.raises(ValueError, match="한도"):
        train_sentence_target.to_example(FakeQwenTokenizer(), train_row)


# ---------------------------------------------------------------- train.jsonl 점검


# 공용 1,658문항 안의 채점 대상 문항은 그대로 읽는다.
# 예: build_sentence_targets가 만든 train.jsonl을 학습 전에 점검할 때.
def test_load_train_reads_scored_shared_questions(tmp_path):
    first_id, second_id = list_scored_shared_ids()[:2]
    train_rows = [build_question_row(first_id), build_question_row(second_id)]
    train_path = write_jsonl(tmp_path / "train.jsonl", train_rows)

    loaded_rows = train_sentence_target.load_train(train_path)

    assert loaded_rows == train_rows


# 같은 문항이 두 번 들어 있으면 멈춘다.
# 예: 정답을 만들다 같은 id를 두 줄로 썼을 때.
def test_load_train_stops_on_repeated_id(tmp_path):
    question_id = list_scored_shared_ids()[0]
    train_rows = [build_question_row(question_id), build_question_row(question_id)]
    train_path = write_jsonl(tmp_path / "train.jsonl", train_rows)

    with pytest.raises(ValueError, match="두 번"):
        train_sentence_target.load_train(train_path)


# 공용 1,658문항 밖의 문항이 있으면 멈춘다.
# 예: dev 문항(train:2074)이 학습 파일에 섞였을 때.
def test_load_train_stops_on_id_outside_shared_list(tmp_path):
    train_path = write_jsonl(
        tmp_path / "train.jsonl", [build_question_row("train:2074")]
    )

    with pytest.raises(ValueError, match="공용"):
        train_sentence_target.load_train(train_path)


# 채점 대상이 아닌 문항(전항록·철민)이 있으면 멈춘다.
# 예: scored가 false인 줄을 빼지 않고 넘겼을 때.
def test_load_train_stops_on_unscored_question(tmp_path):
    train_row = build_question_row(list_scored_shared_ids()[0], is_scored=False)
    train_path = write_jsonl(tmp_path / "train.jsonl", [train_row])

    with pytest.raises(ValueError, match="채점 대상"):
        train_sentence_target.load_train(train_path)


# messages에 assistant 답이 섞여 있으면 멈춘다. 학습할 때 answer를 붙이므로 정답이 두 번 들어간다.
# 예: RFT 모양(messages 안에 assistant)으로 만든 파일을 넘겼을 때.
def test_load_train_stops_when_messages_include_assistant(tmp_path):
    train_row = build_question_row(list_scored_shared_ids()[0])
    train_row["messages"].append({"role": "assistant", "content": ANSWER})
    train_path = write_jsonl(tmp_path / "train.jsonl", [train_row])

    with pytest.raises(ValueError, match="system·user"):
        train_sentence_target.load_train(train_path)


# answer가 공백뿐이면 멈춘다.
# 예: 정답 문장을 못 찾고 빈칸으로 남겼을 때.
def test_load_train_stops_on_blank_answer(tmp_path):
    train_row = build_question_row(list_scored_shared_ids()[0], answer="  ")
    train_path = write_jsonl(tmp_path / "train.jsonl", [train_row])

    with pytest.raises(ValueError, match="answer"):
        train_sentence_target.load_train(train_path)


# ---------------------------------------------------------------- 생성 종료 점검


# 생성 종료 점검은 dev 파일에서 채점 대상 문항만 골라 앞 3개를 쓴다.
# 예: dev 파일 맨 앞 두 문항이 전항록(채점 안 함)일 때.
def test_check_dev_rows_skip_unscored_and_take_first_three(tmp_path):
    dev_rows = [
        build_question_row(f"train:{number}", is_scored=number > 2)
        for number in range(1, 7)
    ]
    dev_path = write_jsonl(tmp_path / "dev.jsonl", dev_rows)

    check_dev_rows = train_sentence_target.load_check_dev_rows(dev_path)

    assert [dev_row["id"] for dev_row in check_dev_rows] == [
        "train:3",
        "train:4",
        "train:5",
    ]


# 채점 대상 문항이 3개보다 적으면 학습 전에 멈춘다.
# 예: dev 파일에 scored 칸을 빼먹었을 때.
def test_check_dev_rows_stop_when_fewer_than_three_scored(tmp_path):
    dev_rows = [build_question_row("train:1"), build_question_row("train:2")]
    dev_path = write_jsonl(tmp_path / "dev.jsonl", dev_rows)

    with pytest.raises(ValueError, match="3개"):
        train_sentence_target.load_check_dev_rows(dev_path)


# ---------------------------------------------------------------- 도우미


# Qwen3 채팅 템플릿(thinking 꺼짐)과 글자 단위 인코딩을 흉내 낸다. 글자 하나가 토큰 하나다.
# 예: to_example이 입력과 정답 토큰을 나누는지 transformers 없이 볼 때.
class FakeQwenTokenizer:
    # messages를 ChatML 글로 그린다. 생성 프롬프트를 붙이면 빈 생각 칸까지 그린다.
    # 예: to_example이 입력만 그릴 때와 정답까지 그릴 때 모두 부른다.
    def apply_chat_template(
        self, messages, tokenize, add_generation_prompt, enable_thinking
    ):
        text = "".join(self.render_message(message) for message in messages)
        if add_generation_prompt:
            return text + ASSISTANT_START
        return text

    # 메시지 하나를 그린다. assistant는 빈 생각 칸 뒤에 답과 끝 토큰을 붙인다.
    # 예: apply_chat_template이 메시지마다 부른다.
    def render_message(self, message):
        if message["role"] == "assistant":
            return ASSISTANT_START + message["content"] + "<|im_end|>\n"
        return f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"

    # 정답 앞까지(생성 프롬프트 포함) 그린 글을 돌려준다.
    # 예: 테스트가 가려야 할 입력 길이를 셀 때.
    def render_prompt(self, messages):
        return self.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    # 글자마다 코드 값을 토큰 ID로 쓴다.
    # 예: to_example이 그린 글을 토큰으로 바꿀 때.
    def encode(self, text, add_special_tokens):
        return [ord(character) for character in text]

    # 토큰 ID를 다시 글로 바꾼다.
    # 예: 학습 대상 토큰이 무슨 글인지 확인할 때.
    def decode(self, token_ids):
        return "".join(chr(token_id) for token_id in token_ids)


# 정답 앞의 빈 생각 칸을 빼고 그리는 가짜 토크나이저다. 입력 글이 전체 글의 앞부분이 아니게 된다.
# 예: 템플릿이 바뀌어 정답 위치가 어긋났을 때 to_example이 멈추는지 볼 때.
class ThinkingDroppingTokenizer(FakeQwenTokenizer):
    # assistant만 생각 칸 없이 그린다.
    # 예: apply_chat_template이 메시지마다 부른다.
    def render_message(self, message):
        if message["role"] == "assistant":
            return "<|im_start|>assistant\n" + message["content"] + "<|im_end|>\n"
        return super().render_message(message)


# train.jsonl 한 줄 모양(id·persona·scored·answer_source·tone·messages·answer)을 만든다.
# 예: 테스트마다 고쳐 쓸 기본 줄.
def build_question_row(
    question_id: str, answer: str = ANSWER, is_scored: bool = True
) -> dict:
    evidence = [{"id": "S1", "title": "문서 제목", "text": "정답 지문"}]
    user_content = {"post": "질문", "target": "질문", "evidence": evidence}
    return {
        "id": question_id,
        "persona": "source_regular",
        "scored": is_scored,
        "answer_source": "sentence",
        "tone": "eum",
        "messages": [
            {"role": "system", "content": "지문만 근거로 답한다."},
            {"role": "user", "content": json.dumps(user_content, ensure_ascii=False)},
        ],
        "answer": answer,
    }


# 공용 학습 문항 중 채점 대상 id를 배정표 순서대로 돌려준다.
# 예: load_train을 통과해야 하는 줄을 만들 때.
def list_scored_shared_ids() -> list[str]:
    return [
        persona_record["question_id"]
        for persona_record in read_rows(TRAIN_PERSONAS)
        if persona_record["scored"]
    ]


# 줄들을 UTF-8 jsonl로 쓰고 경로를 돌려준다.
# 예: 테스트마다 train.jsonl·dev.jsonl을 만들 때.
def write_jsonl(path: Path, question_rows: list[dict]) -> Path:
    lines = [
        json.dumps(question_row, ensure_ascii=False) + "\n"
        for question_row in question_rows
    ]
    path.write_text("".join(lines), encoding="utf-8", newline="\n")
    return path
