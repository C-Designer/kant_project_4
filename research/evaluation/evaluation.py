"""3인 SFT 비교 평가(dev·test 공용): 답 생성 → 판정 시트 → 판정 집계, 정답 loss.
기준은 research-spec.md 2·5절이고, 명령별 사용법은 --help로 본다.
Colab은 rank-bm25를 더 설치하고, Windows 로컬은 python -X utf8로 실행한다."""

import argparse
import csv
import hashlib
import json
from datetime import datetime
from importlib import metadata
from pathlib import Path

import yaml

from research.evaluation import community_inputs
from research.evaluation.questions import evaluation_questions
from scripts.freeze_splits import DATA, read_rows

BASE_MODEL = "unsloth/Qwen3-14B-unsloth-bnb-4bit"
BASE_REVISION = "46105e245750aad3be7fd1d81c21cb03a0e438ed"
MAX_INPUT_TOKENS = community_inputs.MAX_INPUT_TOKENS
MAX_OUTPUT_TOKENS = 512
# generation_config.json(리비전 46105e2)의 eos_token_id 두 개다. 어느 쪽이 나와도 멈춘다.
EOS_TOKENS = ("<|im_end|>", "<|endoftext|>")
# 실행 기록에 남기는 값이자 실제 생성에 쓰는 값이다. 바꿀 때는 여기만 고친다.
GENERATION_SETTINGS = {
    "temperature": 0,
    "top_p": 1,
    "seed": 42,
    "max_input_tokens": MAX_INPUT_TOKENS,
    "max_new_tokens": MAX_OUTPUT_TOKENS,
    "repetition_penalty": 1.0,
    "enable_thinking": False,
    "batch_size": 1,
}
# 스펙 2절 "각자 Colab L4 · 패키지는 학습과 같음". 스펙이 고정한 버전 중 추론에 쓰는 것만
# 검사하고(trl은 학습에만 쓴다), 스펙에 없는 나머지는 실행 기록에 남기기만 한다.
REQUIRED_GPU = "L4"
PINNED_PACKAGES = {
    "torch": "2.8.0",
    "transformers": "4.56.2",
    "unsloth": "2025.10.12",
    "peft": "0.17.1",
}
RECORDED_PACKAGES = (*PINNED_PACKAGES, "unsloth_zoo", "bitsandbytes", "accelerate")
WINDOWS_UTF8_HINT = "팀 데이터를 cp949로 읽다 멈췄다. Windows는 python -X utf8 -m ...로 실행한다"
SPLIT_NAMES = {"dev": "dev", "final": "test"}  # 스펙 표는 final 분할을 test라고 쓴다
# 오답 원인 3종(docs/01-assignment-brief.md). 판정 시트 error_cause 칸에 이 글자 그대로 쓴다.
ERROR_CAUSES = ("검색 근거 부족", "근거 누락", "근거 해석 오류")
# 정답 지문을 넣고 자르지 않으므로 앞의 두 원인이 나오면 시험지부터 본다(스펙 5절)
SHEET_ERROR_CAUSES = ERROR_CAUSES[:2]
REVIEW_SALT = "review-v1:"
REVIEW_LABELS = "ABCDEFGH"
# 정확성·입력 근거를 매기는 동안 페르소나를 가린다(스펙 5절 판정 절차).
# 페르소나는 review-personas.csv에 같은 줄 순서로 따로 쓰고, 말투(tone)를 달 때 연다.
REVIEW_COLUMNS = (
    "id",
    "label",
    "scored",
    "question",
    "reference",
    "evidence",
    "answer",
    "accuracy",
    "grounding",
    "error_cause",
    "evidence_quote",
    "reason",
    "recheck",
    "tone",
)
PERSONA_COLUMNS = ("id", "label", "persona", "instruction", "example")
KEY_COLUMNS = ("id", "label", "model")
REVIEW_FILE_NAMES = ("review.csv", "review-personas.csv", "review-key.csv")
# 답 파일끼리 같아야 비교할 수 있는 실행 조건
SHARED_RUN_KEYS = (
    "split",
    "sheet_sha256",
    "assignment_sha256",
    "prompt_sha256",
    "base_model",
    "base_revision",
    "generation",
)
MANIFEST_KEYS = (*SHARED_RUN_KEYS, "model", "adapter", "adapter_sha256", "sessions")
# 정답 loss는 학습 loss처럼 정답 토큰만 센다. 끝 토큰은 버전마다 달라서(<|im_end|>·<|endoftext|>) 뺀다.
LOSS_TARGET = (
    "채점 대상 문항(dry_joker·claim_checker 제외)의 정답 토큰만(끝 토큰 제외). "
    "입력은 기본 모델 채팅 템플릿·thinking 꺼짐"
)
LOSS_ROLES = ("system", "user")


# 시험지·답·판정 검사에 실패하면 내는 예외다.
# 예: 시험지 sha256이 적어 둔 값과 다르면 generate가 이 예외로 멈춘다.
class EvaluationError(Exception):
    pass


# 봉인한 시험지의 문항마다 답을 만들어 answers_path에 덧붙인다. 어긋나면 EvaluationError다.
# 예: Colab에서 기본 모델(adapter_path=None)과 어댑터 3개를 같은 시험지로 돌릴 때.
def generate_answers(
    split: str,
    sheet_path: Path,
    sheet_sha256: str,
    model_name: str,
    adapter_path: Path | None,
    answers_path: Path,
    prompt_path: Path = community_inputs.PROMPT,
) -> None:
    _check_colab_environment()  # 시험지·모델을 읽기 전에 GPU·패키지부터 본다
    import unsloth  # noqa: F401  Colab에만 있다. transformers보다 먼저 불러야 최적화된다

    sheet_rows = load_sealed_sheet(split, sheet_path, sheet_sha256, prompt_path)
    tokenizer = _load_tokenizer()
    _check_input_tokens(tokenizer, sheet_rows)  # 14B를 올리기 전에 싸게 멈춘다
    run_settings = _build_run_settings(split, sheet_sha256, model_name, adapter_path)
    _save_or_check_manifest(answers_path, run_settings)
    _drop_partial_last_line(answers_path)
    pending_rows = _find_pending_rows(sheet_rows, answers_path)
    if pending_rows:
        _save_session(answers_path)
        model = _load_model(adapter_path)
        _generate_and_append_answers(
            model, tokenizer, pending_rows, answers_path, model_name
        )
    print(_summarize_answers(answers_path, len(sheet_rows)))


# sha256이 적어 둔 값과 같고 스펙 시험지 형식을 지키는 시험지 줄을 돌려준다. 어긋나면 EvaluationError다.
# 예: 방해 지문을 넣은 내 시험지를 첫 평가 전에 점검할 때.
def load_sealed_sheet(
    split: str,
    sheet_path: Path,
    sheet_sha256: str,
    prompt_path: Path = community_inputs.PROMPT,
) -> list[dict]:
    _check_split(split)
    actual_sha256 = _hash_file(sheet_path)
    if actual_sha256 != sheet_sha256:
        raise EvaluationError(
            f"{sheet_path} sha256 {actual_sha256}가 적어 둔 값 {sheet_sha256}와 다르다"
        )
    sheet_rows = _read_jsonl(sheet_path)
    _check_sheet(split, sheet_rows, _load_community_prompt(prompt_path))
    return sheet_rows


# 모델 이름·페르소나를 가리고 답 순서를 섞은 판정 시트를 output_dir에 쓴다. 어긋나면 EvaluationError다.
# 예: dev 답 4벌(기본 모델 + 팀원 3명)을 사람이 판정하기 전에.
def write_review_sheet(
    split: str,
    sheet_path: Path,
    answers_paths: list[Path],
    output_dir: Path,
    prompt_path: Path = community_inputs.PROMPT,
) -> None:
    _check_split(split)
    _check_review_files_are_new(output_dir)
    sheet_rows = _read_jsonl(sheet_path)
    answer_sets = _load_answer_sets(answers_paths)
    _check_answers_match_sheet(answer_sets, split, _hash_file(sheet_path))
    personas = _load_community_prompt(prompt_path)["personas"]
    questions_by_id = {question["id"]: question for question in _load_questions(split)}
    review_rows, persona_rows, key_rows = _build_review_rows(
        split, sheet_rows, answer_sets, questions_by_id, personas
    )
    _write_csv(output_dir / "review.csv", REVIEW_COLUMNS, review_rows)
    _write_csv(output_dir / "review-personas.csv", PERSONA_COLUMNS, persona_rows)
    _write_csv(output_dir / "review-key.csv", KEY_COLUMNS, key_rows)
    print(f"판정 시트 {len(review_rows)}줄 · {output_dir}")


# 채운 판정 시트를 모델별로 세어 스펙 5절에 붙일 마크다운 표를 돌려준다. 어긋나면 EvaluationError다.
# 예: dev 판정을 마친 뒤 research-spec.md 5절 표를 채울 때.
def tally_judgments(
    review_path: Path, key_path: Path, answers_paths: list[Path]
) -> str:
    answer_sets = _load_answer_sets(answers_paths)
    base_model_name = _find_base_model_name(answer_sets)
    review_rows_by_answer = _attach_models(
        _read_csv(review_path, REVIEW_COLUMNS), _read_csv(key_path, KEY_COLUMNS)
    )
    judgments = _parse_judgments(review_rows_by_answer, answer_sets)
    split_name = SPLIT_NAMES[_find_first_manifest(answer_sets)["split"]]
    sections = (
        _build_condition_lines(answer_sets),
        _build_result_table(judgments, base_model_name, split_name),
        _build_base_comparison_table(judgments, base_model_name, split_name),
        _build_error_cause_table(judgments, split_name),
        _build_run_table(answer_sets),
        _build_follow_up_lines(judgments),
    )
    return "\n\n".join(sections)


# 정답 시트의 정답을 모델이 얼마나 잘 맞히는지 문항마다 loss로 재어 output_path에 쓴다. 어긋나면 EvaluationError다.
# 예: 버전마다 dev 정답 시트로 기본 모델과 팀원 어댑터 3개의 loss를 비교할 때.
def measure_answer_loss(
    split: str,
    loss_sheet_path: Path,
    loss_sheet_sha256: str,
    model_name: str,
    adapter_path: Path | None,
    output_path: Path,
) -> None:
    _check_colab_environment()  # 정답 시트·모델을 읽기 전에 GPU·패키지부터 본다
    import unsloth  # noqa: F401  Colab에만 있다. transformers보다 먼저 불러야 최적화된다

    if output_path.exists():
        raise EvaluationError(f"{output_path}가 이미 있다. 다른 --output 경로를 쓴다")
    loss_rows = load_loss_sheet(split, loss_sheet_path, loss_sheet_sha256)
    # dry_joker·claim_checker는 일부러 틀리게 답하는 페르소나라 loss에서 뺀다
    scored_loss_rows = _choose_scored_loss_rows(split, loss_rows)
    # 14B를 올리기 전에 입력·정답 길이부터 본다
    loss_inputs = _to_loss_inputs(_load_tokenizer(), scored_loss_rows)
    loss_conditions = _build_loss_conditions(
        split, loss_sheet_sha256, model_name, adapter_path
    )
    model = _load_model(adapter_path)
    loss_result = _build_loss_result(
        loss_conditions, _measure_question_losses(model, loss_inputs)
    )
    _write_json(output_path, loss_result)
    print(_summarize_loss(loss_result, output_path))


# sha256이 적어 둔 값과 같고 문항이 이 분할과 같은 정답 시트 줄을 돌려준다. 어긋나면 EvaluationError다.
# 예: 문장 정답으로 만든 내 dev 정답 시트를 Colab에 올리기 전에 이 PC에서 점검할 때.
def load_loss_sheet(
    split: str, loss_sheet_path: Path, loss_sheet_sha256: str
) -> list[dict]:
    _check_split(split)
    actual_sha256 = _hash_file(loss_sheet_path)
    if actual_sha256 != loss_sheet_sha256:
        raise EvaluationError(
            f"{loss_sheet_path} sha256 {actual_sha256}가 적어 둔 값과 다르다"
        )
    loss_rows = _read_jsonl(loss_sheet_path)
    _check_loss_rows(split, loss_rows)
    return loss_rows


# generate·review-sheet·tally·loss 중 하나를 실행하고, 검사 실패는 한 줄 오류로 끝낸다.
# 예: python -m research.evaluation.evaluation tally --help
def main() -> None:
    parser = _build_parser()
    arguments = parser.parse_args()
    try:
        _run_command(arguments)
    except EvaluationError as error:
        parser.exit(2, f"평가를 멈췄다: {error}\n")


# ---------------------------------------------------------------- 시험지 검사


# 시험지 전체가 분할 순서·배정표·지시문 v5·지문 규칙을 지키는지 본다.
# 예: load_sealed_sheet가 sha256을 확인한 뒤 내용을 검사할 때.
def _check_sheet(split: str, sheet_rows: list[dict], prompt: dict) -> None:
    questions = _load_questions(split)
    question_ids = [question["id"] for question in questions]
    assignment_rows = _load_checked_assignment_rows(split, question_ids, prompt)
    if [sheet_row.get("id") for sheet_row in sheet_rows] != question_ids:
        raise EvaluationError(f"시험지의 문항 ID·순서가 {split} 분할과 다르다")
    corpus = _load_corpus()
    split_contexts_by_title = _group_split_contexts_by_title(split, corpus)
    for sheet_row, question, assignment_row in zip(
        sheet_rows, questions, assignment_rows
    ):
        gold_document = corpus[question["context_id"]]
        _check_sheet_row(prompt, sheet_row, question, assignment_row, gold_document)
        _check_passages_come_from_split(sheet_row, split_contexts_by_title)


# 배정표를 읽고, 배정 규칙(community_inputs.assign)으로 다시 만든 결과와 같은지 본다.
# 예: 누가 배정표 파일을 손으로 고쳤는지 시험지 검사 전에 볼 때.
def _load_checked_assignment_rows(
    split: str, question_ids: list[str], prompt: dict
) -> list[dict]:
    assignment_path = community_inputs.ASSIGNMENTS[split]
    assignment_rows = read_rows(assignment_path)
    rebuilt_rows = community_inputs.assign(question_ids, list(prompt["personas"]))
    if assignment_rows != rebuilt_rows:
        raise EvaluationError(f"{assignment_path}가 배정 규칙으로 다시 만든 결과와 다르다")
    return assignment_rows


# 시험지 한 줄이 community_inputs.messages()로 만든 결과와 똑같은지 본다.
# 예: 방해 지문을 넣은 줄도 지시문·입력 형식은 같아야 해서 다시 만들어 비교할 때.
def _check_sheet_row(
    prompt: dict,
    sheet_row: dict,
    question: dict,
    assignment_row: dict,
    gold_document: dict,
) -> None:
    question_id = question["id"]
    persona = assignment_row["persona"]
    if (sheet_row.get("persona"), sheet_row.get("scored")) != (
        persona,
        assignment_row["scored"],
    ):
        raise EvaluationError(f"{question_id}: 페르소나·채점 대상이 배정표와 다르다")
    passages = _to_passages(sheet_row)
    # 지문 목록만 각자 다르고 지시문·입력 형식은 같아야 한다(스펙 2절 시험지 형식)
    expected_messages = community_inputs.messages(
        prompt, persona, question["question"], passages
    )
    if sheet_row.get("messages") != expected_messages:
        raise EvaluationError(f"{question_id}: messages가 community_inputs 형식과 다르다")
    if (gold_document["doc_title"], gold_document["context"]) not in passages:
        raise EvaluationError(f"{question_id}: evidence에 정답 지문이 없다")


# evidence 지문마다 같은 분할 문서의 일부인지 본다(스펙 2절 "같은 split의 문서에서만").
# 예: 방해 지문을 corpus 전체에서 뽑아 train·test 문서가 dev 시험지에 섞였을 때.
def _check_passages_come_from_split(
    sheet_row: dict, split_contexts_by_title: dict[str, list[str]]
) -> None:
    for number, (title, text) in enumerate(_to_passages(sheet_row), 1):
        split_contexts = split_contexts_by_title.get(title, [])
        if not any(text in context for context in split_contexts):
            raise EvaluationError(
                f"{sheet_row['id']}: S{number} 지문이 이 분할 문서의 일부가 아니다"
            )


# 이 분할에 속한 문서의 지문을 문서 제목별로 모은다.
# 예: 방해 지문이 같은 분할 문서에서 왔는지 볼 때.
def _group_split_contexts_by_title(
    split: str, corpus: dict[str, dict]
) -> dict[str, list[str]]:
    split_rows = read_rows(Path(f"data/splits/{split}.jsonl"))
    split_document_ids = {split_row["doc_id"] for split_row in split_rows}
    split_contexts_by_title = {}
    for document in corpus.values():
        if document["doc_id"] in split_document_ids:
            titles = split_contexts_by_title.setdefault(document["doc_title"], [])
            titles.append(document["context"])
    return split_contexts_by_title


# 생성에 쓸 토크나이저로 다시 센 입력 길이가 시험지 값과 같고 한도 안인지 본다.
# 예: 14B 모델을 올리기 전에 시험지와 토크나이저가 어긋났는지 싸게 확인할 때.
def _check_input_tokens(tokenizer, sheet_rows: list[dict]) -> None:
    for sheet_row in sheet_rows:
        input_token_count = len(_to_input_ids(tokenizer, sheet_row["messages"]))
        if input_token_count != sheet_row.get("input_tokens"):
            raise EvaluationError(
                f"{sheet_row['id']}: 입력 {input_token_count}토큰이 "
                f"시험지 값 {sheet_row.get('input_tokens')}과 다르다"
            )
        if input_token_count > MAX_INPUT_TOKENS:
            raise EvaluationError(
                f"{sheet_row['id']}: 입력 {input_token_count}토큰이 한도를 넘는다"
            )


# 시험지 user 메시지의 evidence를 (제목, 지문) 목록으로 바꾼다.
# 예: 정답 지문이 들었는지 보거나 판정 시트에 지문을 보여 줄 때.
def _to_passages(sheet_row: dict) -> list[tuple[str, str]]:
    try:
        user_input = json.loads(sheet_row["messages"][1]["content"])
        evidence_items = user_input["evidence"]
        return [(evidence["title"], evidence["text"]) for evidence in evidence_items]
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise EvaluationError(
            f"{sheet_row.get('id')}: user 메시지에서 evidence를 읽지 못했다 ({error!r})"
        ) from error


# community.yaml v5를 읽는다. 줄바꿈만 다른 Windows(CRLF) 사본도 같은 v5로 본다.
# 예: 저장소 파일이 v6으로 바뀐 뒤 git show 743f1e2:prompts/community.yaml 사본을 넘길 때.
def _load_community_prompt(prompt_path: Path) -> dict:
    try:
        prompt_bytes = Path(prompt_path).read_bytes().replace(b"\r\n", b"\n")
    except OSError as error:
        raise EvaluationError(f"{prompt_path}를 읽지 못했다({error})") from error
    if hashlib.sha256(prompt_bytes).hexdigest() != community_inputs.PROMPT_SHA256:
        raise EvaluationError(
            f"{prompt_path}가 community.yaml v5가 아니다. "
            "git show 743f1e2:prompts/community.yaml로 만든 사본을 --prompt로 넘긴다"
        )
    return yaml.safe_load(prompt_bytes.decode("utf-8"))


# 분할 이름이 dev·final 중 하나인지 본다.
# 예: 스펙의 "test"를 그대로 넘겼을 때 final로 쓰라고 알려 준다.
def _check_split(split: str) -> None:
    if split not in community_inputs.ASSIGNMENTS:
        raise EvaluationError(f"분할은 dev 또는 final이다(지금 {split!r}). test는 final이다")


# 이 분할의 평가 문항을 분할 순서대로 읽는다.
# 예: 시험지 문항 순서를 맞춰 보거나 판정 시트에 질문·참조 답을 보여 줄 때.
def _load_questions(split: str) -> list[dict]:
    try:
        return evaluation_questions(split)
    except UnicodeDecodeError as error:
        raise EvaluationError(WINDOWS_UTF8_HINT) from error


# corpus 지문을 context_id별로 읽는다.
# 예: 문항의 정답 지문과 같은 분할 문서를 찾을 때.
def _load_corpus() -> dict[str, dict]:
    try:
        corpus_rows = read_rows(DATA / "corpus.jsonl")
    except UnicodeDecodeError as error:
        raise EvaluationError(WINDOWS_UTF8_HINT) from error
    return {document["context_id"]: document for document in corpus_rows}


# ---------------------------------------------------------------- 답 생성 (Colab)


# GPU가 L4이고 패키지가 학습과 같은 고정 버전인지 본다. 다르면 EvaluationError다.
# 예: L4가 없어 A100으로 바꾼 날 생성을 시작하기 전에 멈춘다.
def _check_colab_environment() -> None:
    import torch  # Colab에만 있다

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "없음"
    installed_versions = {
        package: _find_version(package) for package in PINNED_PACKAGES
    }
    problems = _find_environment_problems(gpu_name, installed_versions)
    if problems:
        raise EvaluationError("스펙 2절 실행 조건과 다르다: " + " / ".join(problems))


# GPU 이름과 설치 버전을 스펙 실행 조건과 비교해 다른 점 목록을 돌려준다. 같으면 빈 목록이다.
# 예: 생성 전 검사와 집계 표의 실행 환경 칸이 함께 쓴다.
def _find_environment_problems(
    gpu_name: str, installed_versions: dict[str, str]
) -> list[str]:
    problems = []
    if REQUIRED_GPU not in gpu_name.split():
        problems.append(f"GPU {gpu_name}(L4가 아니다)")
    for package, pinned_version in PINNED_PACKAGES.items():
        # PyPI 밖에서 받은 torch는 2.8.0+cu128처럼 빌드 표시가 붙는다
        installed_version = installed_versions.get(package, "없음").split("+")[0]
        if installed_version != pinned_version:
            problems.append(f"{package} {installed_version}(학습은 {pinned_version})")
    return problems


# 기본 모델 리비전의 토크나이저를 받는다. 네 모델이 같은 채팅 템플릿을 쓰도록 이것만 쓴다.
# 예: 입력 토큰을 세고 생성 입력을 만들 때.
def _load_tokenizer():
    from transformers import AutoTokenizer  # Colab에만 있다

    return AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)


# 4bit 기본 모델에 어댑터를 얹어 추론 모드로 돌려준다. None이면 기본 모델 그대로다.
# 예: Colab에서 팀원 어댑터 폴더를 넘겨 그 모델의 답을 만들 때.
def _load_model(adapter_path: Path | None):
    import torch  # Colab에만 있다
    from peft import PeftModel
    from unsloth import FastLanguageModel

    model, _ = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        revision=BASE_REVISION,
        max_seq_length=MAX_INPUT_TOKENS + MAX_OUTPUT_TOKENS,
        load_in_4bit=True,
        dtype=torch.bfloat16,
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path))
    FastLanguageModel.for_inference(model)
    return model


# Qwen3 채팅 템플릿으로 messages를 입력 토큰 ID로 바꾼다.
# 예: 입력 길이를 세거나 generate에 넣을 입력을 만들 때.
def _to_input_ids(tokenizer, messages: list[dict]) -> list[int]:
    return tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=GENERATION_SETTINGS["enable_thinking"],
        return_dict=False,
    )


# 답 파일 하나를 끝까지 만드는 동안 바뀌면 안 되는 실행 조건을 모은다.
# 예: 실행 기록(.run.json)을 처음 쓰거나 이어 갈 때 비교할 값.
def _build_run_settings(
    split: str, sheet_sha256: str, model_name: str, adapter_path: Path | None
) -> dict:
    return {
        "split": split,
        "model": model_name,
        "adapter": None if adapter_path is None else str(adapter_path),
        "adapter_sha256": _hash_adapter(adapter_path),
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "sheet_sha256": sheet_sha256,
        "assignment_sha256": _hash_file(community_inputs.ASSIGNMENTS[split]),
        "prompt_sha256": community_inputs.PROMPT_SHA256,
        "generation": GENERATION_SETTINGS,
    }


# 어댑터 가중치 파일의 sha256을 돌려준다. 기본 모델이면 None이다.
# 예: 실행 기록에 어떤 어댑터로 만든 답인지 남길 때.
def _hash_adapter(adapter_path: Path | None) -> str | None:
    if adapter_path is None:
        return None
    return _hash_file(adapter_path / "adapter_model.safetensors")


# 처음이면 실행 기록(.run.json)을 쓰고, 이어 가는 중이면 조건이 같은지 본다.
# 예: Colab이 끊긴 뒤 같은 명령을 다시 실행했을 때.
def _save_or_check_manifest(answers_path: Path, run_settings: dict) -> None:
    manifest_path = _to_manifest_path(answers_path)
    if not manifest_path.exists():
        if answers_path.exists():
            raise EvaluationError(f"{answers_path}는 있는데 {manifest_path}가 없다")
        _write_json(manifest_path, {**run_settings, "sessions": []})
        return
    manifest = _read_json(manifest_path)
    saved_settings = {key: manifest.get(key) for key in run_settings}
    if saved_settings != run_settings:
        raise EvaluationError(
            f"{manifest_path}의 조건이 이번 실행과 다르다. 새 --answers 경로를 쓴다"
        )


# Colab이 쓰다 끊겨 줄바꿈 없이 남은 마지막 줄을 지운다. 그 문항은 다시 만든다.
# 예: 이어 하기 전에 답 파일을 정리할 때.
def _drop_partial_last_line(answers_path: Path) -> None:
    if not answers_path.exists():
        return
    answer_bytes = answers_path.read_bytes()
    if not answer_bytes or answer_bytes.endswith(b"\n"):
        return
    # 글자 중간에서 끊겼을 수 있어 바이트로 자른다
    answers_path.write_bytes(answer_bytes[: answer_bytes.rfind(b"\n") + 1])
    print(f"{answers_path}: 끝나지 않은 마지막 줄을 지우고 이어 간다")


# 답 파일에 아직 없는 시험지 줄을 시험지 순서대로 돌려준다. 다 했으면 빈 목록이다.
# 예: 끊긴 뒤 이어 할 문항만 고를 때.
def _find_pending_rows(sheet_rows: list[dict], answers_path: Path) -> list[dict]:
    if not answers_path.exists():
        return sheet_rows
    answer_rows = _read_jsonl(answers_path)
    answered_ids = {answer_row.get("id") for answer_row in answer_rows}
    sheet_ids = {sheet_row["id"] for sheet_row in sheet_rows}
    if len(answered_ids) != len(answer_rows) or not answered_ids <= sheet_ids:
        raise EvaluationError(f"{answers_path}에 중복이거나 시험지에 없는 문항이 있다")
    return [
        sheet_row for sheet_row in sheet_rows if sheet_row["id"] not in answered_ids
    ]


# 이번 실행의 시각·GPU·패키지 버전을 실행 기록에 덧붙인다(스펙 5절 평가 조건).
# 예: 모델을 올리기 직전에 한 번 부른다.
def _save_session(answers_path: Path) -> None:
    import torch  # Colab에만 있다

    manifest_path = _to_manifest_path(answers_path)
    manifest = _read_json(manifest_path)
    session = {
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "gpu": torch.cuda.get_device_name(0),
        "packages": {package: _find_version(package) for package in RECORDED_PACKAGES},
    }
    manifest["sessions"].append(session)
    _write_json(manifest_path, manifest)


# 남은 문항을 하나씩 생성해 바로 덧붙인다. 끊겨도 앞의 답은 남는다.
# 예: generate_answers가 모델을 올린 뒤 남은 문항을 넘길 때.
def _generate_and_append_answers(
    model, tokenizer, pending_rows: list[dict], answers_path: Path, model_name: str
) -> None:
    from transformers import set_seed  # Colab에만 있다

    set_seed(GENERATION_SETTINGS["seed"])
    eos_token_ids = tokenizer.convert_tokens_to_ids(list(EOS_TOKENS))
    with answers_path.open("a", encoding="utf-8", newline="\n") as answers_file:
        for number, sheet_row in enumerate(pending_rows, 1):
            answer_row = _generate_answer_row(
                model, tokenizer, eos_token_ids, sheet_row, model_name
            )
            answers_file.write(json.dumps(answer_row, ensure_ascii=False) + "\n")
            answers_file.flush()
            print(
                f"{number}/{len(pending_rows)} {sheet_row['id']} "
                f"{answer_row['output_tokens']}토큰 {answer_row['stop_reason']}",
                flush=True,
            )


# 한 문항을 탐욕 디코딩으로 생성해 답 파일 한 줄을 만든다.
# 예: _generate_and_append_answers가 문항마다 부른다.
def _generate_answer_row(
    model, tokenizer, eos_token_ids: list[int], sheet_row: dict, model_name: str
) -> dict:
    import torch  # Colab에만 있다

    input_ids = torch.tensor(
        [_to_input_ids(tokenizer, sheet_row["messages"])], device=model.device
    )
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            do_sample=False,
            # generation_config의 샘플링 기본값(0.6·0.95·20)을 끈다. temperature 0과 같다
            temperature=None,
            top_p=None,
            top_k=None,
            repetition_penalty=GENERATION_SETTINGS["repetition_penalty"],
            max_new_tokens=GENERATION_SETTINGS["max_new_tokens"],
            eos_token_id=eos_token_ids,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_token_ids = output_ids[0, input_ids.shape[-1] :].tolist()
    return {
        "id": sheet_row["id"],
        "model": model_name,
        "persona": sheet_row["persona"],
        "scored": sheet_row["scored"],
        "input_tokens": input_ids.shape[-1],
        "output_tokens": len(new_token_ids),
        "stop_reason": _find_stop_reason(new_token_ids, eos_token_ids),
        "answer": tokenizer.decode(new_token_ids, skip_special_tokens=True).strip(),
    }


# eos로 끝났으면 "eos", 출력 한도에서 잘렸으면 "max_new_tokens"를 돌려준다.
# 예: 답이 512토큰에서 잘렸는지 답 파일에 남길 때.
def _find_stop_reason(new_token_ids: list[int], eos_token_ids: list[int]) -> str:
    if new_token_ids and new_token_ids[-1] in eos_token_ids:
        return "eos"
    return "max_new_tokens"


# 답 수·빈 답·출력 한도 도달 수를 한 줄로 만든다. 다 채웠으면 답 파일 sha256도 붙인다.
# 예: 생성을 마치거나 이어 할 문항이 없을 때 화면에 찍는다.
def _summarize_answers(answers_path: Path, question_count: int) -> str:
    answer_rows = _read_jsonl(answers_path) if answers_path.exists() else []
    empty_count = sum(not answer_row["answer"] for answer_row in answer_rows)
    capped_count = sum(
        answer_row["stop_reason"] == "max_new_tokens" for answer_row in answer_rows
    )
    summary = (
        f"답 {len(answer_rows)}/{question_count} · 빈 답 {empty_count} · "
        f"출력 한도 도달 {capped_count} · {answers_path}"
    )
    if len(answer_rows) < question_count:
        return summary
    return f"{summary} · sha256 {_hash_file(answers_path)}"


# 설치된 패키지 버전을 돌려준다. 없으면 "없음"이다.
# 예: 실행 기록에 unsloth·transformers 버전을 남길 때.
def _find_version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "없음"


# ---------------------------------------------------------------- 답 파일 읽기


# 답 파일들을 모델 이름별로 읽고, 같은 시험지·조건으로 만든 비교 가능한 답인지 본다.
# 예: 판정 시트를 만들기 전과 판정을 집계하기 전에 똑같이 부른다.
def _load_answer_sets(answers_paths: list[Path]) -> dict[str, dict]:
    answer_sets = {}
    for answers_path in answers_paths:
        answer_set = _load_answer_set(answers_path)
        model_name = answer_set["manifest"]["model"]
        if model_name in answer_sets:
            raise EvaluationError(f"모델 이름 {model_name}이 두 번 나온다")
        answer_sets[model_name] = answer_set
    _check_same_run_inputs(answer_sets)
    # 판정을 몇 시간 한 뒤 집계에서 멈추지 않도록 시트를 만들기 전에 본다
    _check_models_can_be_compared(answer_sets)
    return answer_sets


# 답 파일과 실행 기록을 읽고, 둘이 짝이 맞는지와 답이 배정표 문항과 하나씩 맞는지 본다.
# 예: 누락·중복 문항이나 다른 답 파일의 실행 기록을 판정 전에 걸러 낼 때.
def _load_answer_set(answers_path: Path) -> dict:
    manifest = _read_json(_to_manifest_path(answers_path))
    _check_manifest_keys(manifest, answers_path)
    answer_rows = _read_jsonl(answers_path)
    _check_answers_belong_to_manifest(answer_rows, manifest, answers_path)
    return {
        "path": answers_path,
        "manifest": manifest,
        "answer_rows_by_id": {answer_row["id"]: answer_row for answer_row in answer_rows},
    }


# 실행 기록에 필요한 값이 다 있고 분할 이름이 맞는지 본다.
# 예: 실행 기록을 손으로 고쳐 값이 빠졌을 때 알 수 없는 오류 대신 이 예외로 멈춘다.
def _check_manifest_keys(manifest: dict, answers_path: Path) -> None:
    if not isinstance(manifest, dict):
        raise EvaluationError(f"{answers_path}의 실행 기록이 JSON 객체가 아니다")
    missing_keys = [key for key in MANIFEST_KEYS if key not in manifest]
    if missing_keys:
        raise EvaluationError(
            f"{answers_path}의 실행 기록에 {', '.join(missing_keys)}가 없다"
        )
    _check_split(manifest["split"])


# 답 줄의 모델 이름이 실행 기록과 같고, 문항·페르소나가 배정표와 하나씩 맞는지 본다.
# 예: 두 답 파일의 .run.json이 서로 바뀌어 결과가 다른 모델 이름으로 세어질 때.
def _check_answers_belong_to_manifest(
    answer_rows: list[dict], manifest: dict, answers_path: Path
) -> None:
    answer_model_names = {answer_row.get("model") for answer_row in answer_rows}
    if answer_model_names != {manifest["model"]}:
        raise EvaluationError(
            f"{answers_path}의 답 모델 이름이 실행 기록의 {manifest['model']}과 다르다"
        )
    assignment_rows = read_rows(community_inputs.ASSIGNMENTS[manifest["split"]])
    expected_assignments = {
        assignment_row["question_id"]: (
            assignment_row["persona"],
            assignment_row["scored"],
        )
        for assignment_row in assignment_rows
    }
    answer_assignments = {
        answer_row.get("id"): (answer_row.get("persona"), answer_row.get("scored"))
        for answer_row in answer_rows
    }
    if (
        len(answer_assignments) != len(answer_rows)
        or answer_assignments != expected_assignments
    ):
        raise EvaluationError(
            f"{answers_path}: 답이 배정표 문항과 하나씩 맞지 않는다(누락·중복·배정 차이)"
        )


# 모든 답 파일의 분할·시험지·배정표·지시문·생성 설정이 같은지 본다.
# 예: 다른 팀원 시험지로 만든 답이 섞였는지 확인할 때.
def _check_same_run_inputs(answer_sets: dict[str, dict]) -> None:
    first_manifest = _find_first_manifest(answer_sets)
    for model_name, answer_set in answer_sets.items():
        different_keys = [
            key
            for key in SHARED_RUN_KEYS
            if answer_set["manifest"][key] != first_manifest[key]
        ]
        if different_keys:
            raise EvaluationError(
                f"{model_name} 답의 {', '.join(different_keys)}가 다른 답 파일과 다르다"
            )


# 기본 모델 답이 정확히 하나이고, 같은 어댑터로 만든 답이 겹치지 않는지 본다.
# 예: 기본 모델 답을 빠뜨리거나 같은 어댑터를 두 이름으로 돌렸을 때 판정 전에 멈춘다.
def _check_models_can_be_compared(answer_sets: dict[str, dict]) -> None:
    base_model_names = _list_base_model_names(answer_sets)
    if len(base_model_names) != 1:
        raise EvaluationError(
            f"기본 모델(어댑터 없음) 답 파일이 하나여야 한다(지금 {len(base_model_names)}개)"
        )
    adapter_hashes = [
        answer_set["manifest"]["adapter_sha256"]
        for answer_set in answer_sets.values()
        if answer_set["manifest"]["adapter"] is not None
    ]
    if len(adapter_hashes) != len(set(adapter_hashes)):
        raise EvaluationError("같은 어댑터(sha256)로 만든 답 파일이 둘 이상이다")


# 답 파일이 이 분할·이 시험지로 만든 답인지 본다.
# 예: 판정 시트에 보여 줄 지문이 답을 만든 시험지와 같은지 확인할 때.
def _check_answers_match_sheet(
    answer_sets: dict[str, dict], split: str, sheet_sha256: str
) -> None:
    # 모든 답 파일의 조건이 같은 것은 _load_answer_sets가 이미 봤다. 하나만 보면 된다
    first_manifest = _find_first_manifest(answer_sets)
    if first_manifest["split"] != split:
        raise EvaluationError(f"답 파일의 분할이 {split}가 아니다")
    if first_manifest["sheet_sha256"] != sheet_sha256:
        raise EvaluationError("답 파일이 이 시험지로 만든 답이 아니다(sha256이 다르다)")


# 첫 답 파일의 실행 기록을 돌려준다. 조건이 모두 같다는 검사를 마친 뒤에 쓴다.
# 예: 분할 이름·시험지 sha256처럼 모든 답이 같이 쓴 값을 꺼낼 때.
def _find_first_manifest(answer_sets: dict[str, dict]) -> dict:
    return next(iter(answer_sets.values()))["manifest"]


# 어댑터 없이 만든 답 파일의 모델 이름 목록을 돌려준다.
# 예: 기본 모델 답이 정확히 하나인지 볼 때.
def _list_base_model_names(answer_sets: dict[str, dict]) -> list[str]:
    return [
        model_name
        for model_name, answer_set in answer_sets.items()
        if answer_set["manifest"]["adapter"] is None
    ]


# 기본 모델의 모델 이름을 돌려준다. _check_models_can_be_compared를 통과한 뒤에 쓴다.
# 예: 기본 모델 대비 개선·악화를 셀 때 기준 모델을 찾는다.
def _find_base_model_name(answer_sets: dict[str, dict]) -> str:
    return _list_base_model_names(answer_sets)[0]


# ---------------------------------------------------------------- 판정 시트


# 판정 시트·페르소나 시트·열쇠의 줄을 같은 순서로 만든다.
# 예: 문항 315개 × 모델 4개면 세 파일 모두 1,260줄이다.
def _build_review_rows(
    split: str,
    sheet_rows: list[dict],
    answer_sets: dict[str, dict],
    questions_by_id: dict[str, dict],
    personas: dict[str, dict],
) -> tuple[list[dict], list[dict], list[dict]]:
    review_rows, persona_rows, key_rows = [], [], []
    for sheet_row in sheet_rows:
        question_id = sheet_row["id"]
        for label, model_name in _shuffle_models(split, question_id, list(answer_sets)):
            answer_row = answer_sets[model_name]["answer_rows_by_id"][question_id]
            question = questions_by_id[question_id]
            review_row = _build_review_row(sheet_row, question, label, answer_row)
            review_rows.append(review_row)
            persona_rows.append(_build_persona_row(sheet_row, label, personas))
            key_rows.append({"id": question_id, "label": label, "model": model_name})
    return review_rows, persona_rows, key_rows


# 문항마다 모델 순서를 고정된 해시로 섞어 (답 기호, 모델 이름) 목록을 돌려준다.
# 예: 판정자가 A는 늘 기본 모델이라고 짐작하지 못하게 할 때.
def _shuffle_models(
    split: str, question_id: str, model_names: list[str]
) -> list[tuple[str, str]]:
    if len(model_names) > len(REVIEW_LABELS):
        raise EvaluationError(f"모델은 {len(REVIEW_LABELS)}개까지 한 시트에 넣는다")
    shuffled_names = sorted(
        model_names,
        key=lambda model_name: _hash_text(
            f"{REVIEW_SALT}{split}:{question_id}:{model_name}"
        ),
    )
    return list(zip(REVIEW_LABELS, shuffled_names))


# 판정 시트 한 줄을 만든다. 판정 칸은 비워 둔다.
# 예: 문항 하나에 모델 답이 4개면 이 줄이 4개 생긴다.
def _build_review_row(
    sheet_row: dict, question: dict, label: str, answer_row: dict
) -> dict:
    evidence_text = "\n\n".join(
        f"[S{number}] {title}\n{text}"
        for number, (title, text) in enumerate(_to_passages(sheet_row), 1)
    )
    return {
        "id": sheet_row["id"],
        "label": label,
        "scored": "채점" if sheet_row["scored"] else "제외",
        "question": question["question"],
        "reference": question["answer_text"],
        "evidence": evidence_text,
        "answer": answer_row["answer"],
    }


# 페르소나 시트 한 줄을 만든다. 말투를 판정할 지시와 예시를 함께 적는다.
# 예: 정확성·입력 근거를 다 단 뒤 review.csv 옆에 붙여 tone을 달 때.
def _build_persona_row(sheet_row: dict, label: str, personas: dict[str, dict]) -> dict:
    persona = personas[sheet_row["persona"]]
    return {
        "id": sheet_row["id"],
        "label": label,
        "persona": sheet_row["persona"],
        "instruction": persona["instruction"],
        "example": persona["example"],
    }


# 판정 시트 파일이 아직 없는지 본다. 하나라도 있으면 멈춘다.
# 예: 판정을 채운 review.csv를 같은 명령으로 덮어쓰지 않게 할 때.
def _check_review_files_are_new(output_dir: Path) -> None:
    for file_name in REVIEW_FILE_NAMES:
        if (output_dir / file_name).exists():
            raise EvaluationError(
                f"{output_dir / file_name}가 이미 있다. 판정을 덮어쓰지 않도록 멈춘다"
            )


# ---------------------------------------------------------------- 판정 집계


# 열쇠로 판정 시트 줄마다 모델 이름을 되찾아 (모델 이름, 문항 ID)로 묶는다.
# 예: 판정을 마친 review.csv를 집계하기 전에.
def _attach_models(review_rows: list[dict], key_rows: list[dict]) -> dict:
    model_name_by_position = {
        (key_row["id"], key_row["label"]): key_row["model"] for key_row in key_rows
    }
    if len(model_name_by_position) != len(key_rows):
        raise EvaluationError("열쇠에 같은 (문항, 답 기호)가 두 번 나온다")
    review_rows_by_answer = {}
    for review_row in review_rows:
        model_name = model_name_by_position.get((review_row["id"], review_row["label"]))
        answer_key = (model_name, review_row["id"])
        if model_name is None or answer_key in review_rows_by_answer:
            raise EvaluationError(
                f"판정 시트의 {review_row['id']} {review_row['label']}가 "
                "열쇠에 없거나 두 번 나온다"
            )
        review_rows_by_answer[answer_key] = review_row
    return review_rows_by_answer


# 모든 답의 판정을 검사해 {모델 이름: {문항 ID: 판정}}으로 바꾼다.
# 예: 표를 세기 전에 빈 칸·잘못된 값을 한 번에 걸러 낼 때.
def _parse_judgments(
    review_rows_by_answer: dict, answer_sets: dict[str, dict]
) -> dict[str, dict[str, dict]]:
    judgments = {}
    for model_name, answer_set in answer_sets.items():
        judgments[model_name] = {
            question_id: _parse_judgment(
                review_rows_by_answer.get((model_name, question_id)), answer_row
            )
            for question_id, answer_row in answer_set["answer_rows_by_id"].items()
        }
    if sum(map(len, judgments.values())) != len(review_rows_by_answer):
        raise EvaluationError("판정 시트에 답 파일에 없는 답이 있다")
    return judgments


# 판정 시트 한 줄을 스펙 채점 규칙으로 검사해 참·거짓 판정으로 바꾼다.
# 예: 채점 제외 문항에 O를 적었거나 빈 답에 O를 준 줄에서 멈출 때.
def _parse_judgment(review_row: dict | None, answer_row: dict) -> dict:
    position = f"{answer_row['model']} {answer_row['id']}"
    if review_row is None:
        raise EvaluationError(f"{position}: 판정 시트에 없다")
    _check_review_answer(review_row, answer_row, position)
    judgment = {
        "is_scored": answer_row["scored"],
        "is_tone_pass": _parse_mark(review_row, "tone", position),
    }
    if not answer_row["scored"]:
        _check_unscored_cells_are_blank(review_row, position)
        return judgment
    judgment["is_accuracy_pass"] = _parse_mark(review_row, "accuracy", position)
    judgment["is_grounding_pass"] = _parse_mark(review_row, "grounding", position)
    judgment["is_both_pass"] = (
        judgment["is_accuracy_pass"] and judgment["is_grounding_pass"]
    )
    _check_empty_answer_fails(answer_row, judgment, position)
    judgment["error_cause"] = _parse_error_cause(review_row, judgment, position)
    return judgment


# 시트의 답이 답 파일과 같은지 본다. 줄이 섞였거나 스프레드시트가 바꾸면 걸린다.
# 예: 시트에서 '-'로 시작한 답이 수식 오류로 바뀌었을 때.
def _check_review_answer(review_row: dict, answer_row: dict, position: str) -> None:
    if _get_cell_text(review_row, "answer").split() != answer_row["answer"].split():
        raise EvaluationError(f"{position}: 판정 시트의 답이 답 파일과 다르다")


# O·X 칸을 참·거짓으로 바꾼다. 다른 값이면 멈춘다.
# 예: 정확성·입력 근거·말투 칸을 읽을 때.
def _parse_mark(review_row: dict, column: str, position: str) -> bool:
    mark = _get_cell_text(review_row, column).upper()
    if mark not in ("O", "X"):
        raise EvaluationError(f"{position}: {column} 칸은 O 또는 X다(지금 {mark!r})")
    return mark == "O"


# 채점 제외 문항(dry_joker·claim_checker)은 정확성·입력 근거·오답 원인 칸이 비어 있어야 한다.
# 예: 판정자가 제외 문항까지 채점했는지 볼 때.
def _check_unscored_cells_are_blank(review_row: dict, position: str) -> None:
    for column in ("accuracy", "grounding", "error_cause"):
        if _get_cell_text(review_row, column):
            raise EvaluationError(f"{position}: 채점 제외 문항은 {column} 칸을 비운다")


# 빈 답은 정확성·입력 근거 모두 X여야 한다(스펙 2절 채점).
# 예: 모델이 아무것도 생성하지 않은 문항에 O를 준 판정에서 멈출 때.
def _check_empty_answer_fails(answer_row: dict, judgment: dict, position: str) -> None:
    if answer_row["answer"].strip():
        return
    if judgment["is_accuracy_pass"] or judgment["is_grounding_pass"]:
        raise EvaluationError(f"{position}: 빈 답은 정확성·입력 근거 모두 X다")


# 두 기준을 함께 통과하지 못한 답의 오답 원인을 돌려준다. 통과한 답은 None이다.
# 예: 스펙 5절 오답 원인 표를 셀 때.
def _parse_error_cause(review_row: dict, judgment: dict, position: str) -> str | None:
    error_cause = _get_cell_text(review_row, "error_cause")
    if judgment["is_both_pass"] and error_cause:
        raise EvaluationError(f"{position}: 두 기준을 통과한 답은 error_cause를 비운다")
    if judgment["is_both_pass"]:
        return None
    if error_cause not in ERROR_CAUSES:
        raise EvaluationError(
            f"{position}: error_cause는 {' / '.join(ERROR_CAUSES)} 중 하나다"
        )
    return error_cause


# CSV 칸 값을 앞뒤 공백 없이 돌려준다. 스프레드시트가 끝 칸을 비워 내보내 None이면 빈 글자다.
# 예: 판정 칸을 읽을 때 늘 이것을 거친다.
def _get_cell_text(review_row: dict, column: str) -> str:
    return (review_row.get(column) or "").strip()


# 모든 모델이 같이 쓴 분할·시험지·배정표·지시문 sha256을 목록으로 적는다.
# 예: 스펙 5절 평가 조건 표의 sha256 확인 칸에 옮겨 적을 때.
def _build_condition_lines(answer_sets: dict[str, dict]) -> str:
    manifest = _find_first_manifest(answer_sets)
    return "\n".join(
        (
            f"- 시험지: {SPLIT_NAMES[manifest['split']]}",
            f"- 시험지 sha256: `{manifest['sheet_sha256']}`",
            f"- 배정표 sha256: `{manifest['assignment_sha256']}`",
            f"- 지시문 sha256: `{manifest['prompt_sha256']}`",
        )
    )


# 스펙 5절 "4개 모델 결과" 표를 만든다. 정확성·입력 근거는 채점 대상, 말투는 전체 문항이 분모다.
# 예: tally 출력의 두 번째 표.
def _build_result_table(
    judgments: dict[str, dict[str, dict]], base_model_name: str, split_name: str
) -> str:
    table_rows = [
        _build_result_row(
            split_name, _to_model_label(model_name, base_model_name), model_judgments
        )
        for model_name, model_judgments in judgments.items()
    ]
    headers = (
        "시험지",
        "모델",
        "정확성",
        "입력 근거",
        "두 기준 동시 통과",
        "입력 근거 미충족",
        "말투",
    )
    return _to_markdown_table(headers, table_rows)


# 한 모델의 판정을 세어 결과 표 한 줄을 만든다.
# 예: _build_result_table이 모델마다 부른다.
def _build_result_row(
    split_name: str, model_label: str, model_judgments: dict[str, dict]
) -> tuple:
    all_judgments = list(model_judgments.values())
    scored_judgments = [judgment for judgment in all_judgments if judgment["is_scored"]]
    scored_count = len(scored_judgments)
    accuracy_count = _count_passes(scored_judgments, "is_accuracy_pass")
    grounding_count = _count_passes(scored_judgments, "is_grounding_pass")
    both_count = _count_passes(scored_judgments, "is_both_pass")
    tone_count = _count_passes(all_judgments, "is_tone_pass")
    return (
        split_name,
        model_label,
        f"{accuracy_count}/{scored_count}",
        f"{grounding_count}/{scored_count}",
        f"{both_count}/{scored_count}",
        scored_count - grounding_count,
        f"{tone_count}/{len(all_judgments)}",
    )


# 판정 목록에서 한 항목이 O인 수를 센다.
# 예: _count_passes(scored_judgments, "is_accuracy_pass")
def _count_passes(judgment_list: list[dict], pass_name: str) -> int:
    return sum(judgment[pass_name] for judgment in judgment_list)


# 스펙 5절 "기본 모델 대비" 표를 만든다. 채점 대상 문항의 두 기준 동시 통과로 센다.
# 예: 팀원 모델마다 개선·유지·악화 문항 수를 볼 때.
def _build_base_comparison_table(
    judgments: dict[str, dict[str, dict]], base_model_name: str, split_name: str
) -> str:
    base_judgments = judgments[base_model_name]
    table_rows = []
    for model_name, model_judgments in judgments.items():
        if model_name == base_model_name:
            continue
        pair_counts = _compare_with_base(base_judgments, model_judgments)
        table_rows.append((split_name, model_name, *pair_counts))
    headers = (
        "시험지",
        "모델",
        "개선 (기본 X → O)",
        "유지 (둘 다 O)",
        "유지 (둘 다 X)",
        "악화 (기본 O → X)",
    )
    return _to_markdown_table(headers, table_rows)


# (기본 통과, 이 모델 통과) 짝을 세어 개선·유지 O·유지 X·악화 순으로 돌려준다.
# 예: _build_base_comparison_table이 모델마다 부른다.
def _compare_with_base(base_judgments: dict, model_judgments: dict) -> tuple[int, ...]:
    # 개선(기본 X → O), 유지 O, 유지 X, 악화(기본 O → X) 순서다
    pass_pairs = [(False, True), (True, True), (False, False), (True, False)]
    pair_counts = dict.fromkeys(pass_pairs, 0)
    for question_id, base_judgment in base_judgments.items():
        if not base_judgment["is_scored"]:
            continue
        model_judgment = model_judgments[question_id]
        pass_pair = (base_judgment["is_both_pass"], model_judgment["is_both_pass"])
        pair_counts[pass_pair] += 1
    return tuple(pair_counts.values())


# 스펙 5절 "오답 원인" 표를 만든다. 정답 지문을 넣었으므로 앞의 두 칸은 0이어야 한다.
# 예: 0이 아니면 _build_follow_up_lines가 시험지부터 보라고 경고한다.
def _build_error_cause_table(
    judgments: dict[str, dict[str, dict]], split_name: str
) -> str:
    table_rows = []
    for model_name, model_judgments in judgments.items():
        error_causes = [
            judgment.get("error_cause") for judgment in model_judgments.values()
        ]
        cause_counts = [error_causes.count(cause) for cause in ERROR_CAUSES]
        table_rows.append((split_name, model_name, *cause_counts))
    return _to_markdown_table(("시험지", "모델", *ERROR_CAUSES), table_rows)


# 스펙 5절 평가 조건 중 모델별 어댑터·GPU·실행 환경·실행 시각·답 파일 표를 만든다.
# 예: 어떤 어댑터·환경으로 만든 답인지 결과 옆에 남길 때.
def _build_run_table(answer_sets: dict[str, dict]) -> str:
    table_rows = [
        _build_run_row(model_name, answer_set)
        for model_name, answer_set in answer_sets.items()
    ]
    headers = (
        "모델",
        "어댑터",
        "어댑터 sha256",
        "GPU",
        "실행 환경",
        "첫 실행",
        "답 파일 sha256",
        "답",
        "빈 답",
        "출력 한도 도달",
    )
    return _to_markdown_table(headers, table_rows)


# 실행 기록과 답 파일로 실행 표 한 줄을 만든다.
# 예: _build_run_table이 모델마다 부른다.
def _build_run_row(model_name: str, answer_set: dict) -> tuple:
    manifest = answer_set["manifest"]
    sessions = manifest["sessions"]
    answer_rows = list(answer_set["answer_rows_by_id"].values())
    empty_count = sum(not answer_row["answer"] for answer_row in answer_rows)
    capped_count = sum(
        answer_row["stop_reason"] == "max_new_tokens" for answer_row in answer_rows
    )
    return (
        model_name,
        manifest["adapter"] or "없음",
        manifest["adapter_sha256"] or "-",
        ", ".join(sorted({session["gpu"] for session in sessions})) or "-",
        _to_environment_status(sessions),
        sessions[0]["started_at"] if sessions else "-",
        _hash_file(answer_set["path"]),
        len(answer_rows),
        empty_count,
        capped_count,
    )


# 실행 세션들의 GPU·패키지가 스펙과 같은지 한 칸 글로 만든다.
# 예: "스펙과 같음" 또는 "transformers 4.57.1(학습은 4.56.2)".
def _to_environment_status(sessions: list[dict]) -> str:
    if not sessions:
        return "-"
    problems = []
    for session in sessions:
        problems.extend(_find_environment_problems(session["gpu"], session["packages"]))
    return " / ".join(dict.fromkeys(problems)) or "스펙과 같음"


# 두 번째 검수 대상(모델끼리 동시 통과가 갈린 채점 문항)과 시험지 점검 경고를 적는다.
# 예: 스펙 5절 "모델 사이에 통과가 갈린 문항은 두 번째 검수자가 대조한다".
def _build_follow_up_lines(judgments: dict[str, dict[str, dict]]) -> str:
    disagreeing_ids = _find_disagreeing_question_ids(judgments)
    lines = [
        f"- 두 번째 검수 대상(모델끼리 동시 통과가 갈린 문항) {len(disagreeing_ids)}개: "
        + (", ".join(disagreeing_ids) or "없음")
    ]
    sheet_cause_count = _count_sheet_error_causes(judgments)
    if sheet_cause_count:
        lines.append(
            f"- 경고: {' · '.join(SHEET_ERROR_CAUSES)}가 {sheet_cause_count}건이다. "
            "정답 지문을 넣고 자르지 않았으므로 0이어야 한다. 시험지부터 확인한다"
        )
    return "\n".join(lines)


# 채점 대상 중 모델끼리 두 기준 동시 통과가 갈린 문항 ID를 문항 순서대로 돌려준다.
# 예: 두 번째 검수자에게 넘길 문항을 고를 때.
def _find_disagreeing_question_ids(judgments: dict[str, dict[str, dict]]) -> list[str]:
    first_model_judgments = next(iter(judgments.values()))
    disagreeing_ids = []
    for question_id, first_judgment in first_model_judgments.items():
        if not first_judgment["is_scored"]:
            continue
        pass_results = {
            model_judgments[question_id]["is_both_pass"]
            for model_judgments in judgments.values()
        }
        if len(pass_results) > 1:
            disagreeing_ids.append(question_id)
    return disagreeing_ids


# 시험지 문제를 뜻하는 오답 원인(검색 근거 부족·근거 누락) 수를 모든 모델에서 센다.
# 예: 0이 아니면 집계 아래에 경고를 붙인다.
def _count_sheet_error_causes(judgments: dict[str, dict[str, dict]]) -> int:
    sheet_cause_count = 0
    for model_judgments in judgments.values():
        sheet_cause_count += sum(
            judgment.get("error_cause") in SHEET_ERROR_CAUSES
            for judgment in model_judgments.values()
        )
    return sheet_cause_count


# 표에 쓸 모델 이름을 돌려준다. 기본 모델에는 표시를 붙인다.
# 예: "base" → "base (기본 모델)".
def _to_model_label(model_name: str, base_model_name: str) -> str:
    if model_name == base_model_name:
        return f"{model_name} (기본 모델)"
    return model_name


# 첫 두 열은 왼쪽, 나머지는 오른쪽 정렬인 마크다운 표를 만든다.
# 예: 숫자 칸이 많은 결과 표를 research-spec.md에 붙일 때.
def _to_markdown_table(headers: tuple, table_rows: list[tuple]) -> str:
    alignments = tuple("---" if index < 2 else "---:" for index in range(len(headers)))
    lines = [_to_markdown_row(headers), _to_markdown_row(alignments)]
    lines.extend(_to_markdown_row(table_row) for table_row in table_rows)
    return "\n".join(lines)


# 칸 목록을 마크다운 표 한 줄로 바꾼다.
# 예: ("base", 3) → "| base | 3 |".
def _to_markdown_row(cells: tuple) -> str:
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


# ---------------------------------------------------------------- 정답 loss (Colab)


# 정답 시트 줄마다 형식을 보고, 이 분할 문항을 빠짐·중복 없이 담았는지 본다.
# 예: 다른 분할 문항이 섞였거나 문장으로 못 바꾼 문항을 빼 버렸을 때.
def _check_loss_rows(split: str, loss_rows: list[dict]) -> None:
    for loss_row in loss_rows:
        _check_loss_row(loss_row)
    question_ids = [question["id"] for question in _load_questions(split)]
    loss_row_ids = [loss_row["id"] for loss_row in loss_rows]
    if sorted(loss_row_ids) != sorted(question_ids):
        raise EvaluationError(
            f"정답 시트 문항이 {split} 분할 {len(question_ids)}문항과 다르다"
            "(빠짐·중복·다른 분할)"
        )


# 배정표에서 채점 대상인 문항의 줄만 고른다. 나머지 줄은 내용을 보지 않는다.
# 예: dev 315줄에서 loss를 잴 237줄만 남길 때.
def _choose_scored_loss_rows(split: str, loss_rows: list[dict]) -> list[dict]:
    assignment_rows = read_rows(community_inputs.ASSIGNMENTS[split])
    scored_ids = {
        assignment_row["question_id"]
        for assignment_row in assignment_rows
        if assignment_row["scored"]
    }
    return [loss_row for loss_row in loss_rows if loss_row["id"] in scored_ids]


# 정답 시트 한 줄이 id·messages(system·user, 마지막은 user)·answer를 갖췄는지 본다.
# 예: answer가 비었거나 messages에 assistant 답이 섞였을 때.
def _check_loss_row(loss_row: dict) -> None:
    question_id = loss_row.get("id")
    messages = loss_row.get("messages")
    answer = loss_row.get("answer")
    if not isinstance(question_id, str):
        raise EvaluationError(f"정답 시트 줄에 글자 id가 없다: {loss_row!r:.80}")
    if not isinstance(answer, str) or not answer.strip():
        raise EvaluationError(f"{question_id}: answer가 비었다")
    if not isinstance(messages, list) or not messages:
        raise EvaluationError(f"{question_id}: messages가 비었다")
    if not all(_is_loss_message(message) for message in messages):
        raise EvaluationError(
            f"{question_id}: messages에는 role이 system·user이고 content가 글자인 항목만 둔다"
        )
    if messages[-1]["role"] != "user":
        raise EvaluationError(f"{question_id}: messages의 마지막은 user여야 한다")


# messages 항목 하나가 system·user 역할에 글자 content를 가졌는지 돌려준다.
# 예: _check_loss_row가 항목마다 부른다.
def _is_loss_message(message) -> bool:
    if not isinstance(message, dict):
        return False
    return message.get("role") in LOSS_ROLES and isinstance(message.get("content"), str)


# 정답 시트 줄마다 입력·정답 토큰 ID를 만들고 길이 한도를 본다.
# 예: 14B 모델을 올리기 전에 너무 긴 입력·정답을 싸게 걸러 낼 때.
def _to_loss_inputs(tokenizer, loss_rows: list[dict]) -> list[dict]:
    loss_inputs = []
    for loss_row in loss_rows:
        prompt_ids = _to_input_ids(tokenizer, loss_row["messages"])
        answer_ids = tokenizer.encode(loss_row["answer"], add_special_tokens=False)
        _check_loss_lengths(loss_row["id"], len(prompt_ids), len(answer_ids))
        loss_inputs.append(
            {"id": loss_row["id"], "prompt_ids": prompt_ids, "answer_ids": answer_ids}
        )
    return loss_inputs


# 입력·정답 토큰 수가 스펙 한도(입력 3,584 · 출력 512) 안인지 본다.
# 예: 문장 정답이 512토큰을 넘거나 방해 지문으로 입력이 넘칠 때.
def _check_loss_lengths(
    question_id: str, prompt_token_count: int, answer_token_count: int
) -> None:
    if prompt_token_count > MAX_INPUT_TOKENS:
        raise EvaluationError(
            f"{question_id}: 입력 {prompt_token_count}토큰이 한도 {MAX_INPUT_TOKENS}를 넘는다"
        )
    if not 0 < answer_token_count <= MAX_OUTPUT_TOKENS:
        raise EvaluationError(
            f"{question_id}: 정답 {answer_token_count}토큰이 1~{MAX_OUTPUT_TOKENS} 밖이다"
        )


# 정답 loss를 잰 조건(정답 시트·모델·어댑터·GPU·패키지)을 모은다. 어댑터 파일이 없으면 여기서 멈춘다.
# 예: 14B를 올리기 전에 한 번 부른다.
def _build_loss_conditions(
    split: str, loss_sheet_sha256: str, model_name: str, adapter_path: Path | None
) -> dict:
    import torch  # Colab에만 있다

    return {
        "split": split,
        "loss_sheet_sha256": loss_sheet_sha256,
        "model": model_name,
        "adapter": None if adapter_path is None else str(adapter_path),
        "adapter_sha256": _hash_adapter(adapter_path),
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "loss_target": LOSS_TARGET,
        "measured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "gpu": torch.cuda.get_device_name(0),
        "packages": {package: _find_version(package) for package in RECORDED_PACKAGES},
    }


# 문항마다 정답 토큰 평균 loss를 재고 진행을 한 줄씩 찍는다.
# 예: measure_answer_loss가 모델을 올린 뒤 부른다.
def _measure_question_losses(model, loss_inputs: list[dict]) -> list[dict]:
    question_losses = []
    for number, loss_input in enumerate(loss_inputs, 1):
        answer_ids = loss_input["answer_ids"]
        loss_sum = _sum_answer_loss(model, loss_input["prompt_ids"], answer_ids)
        question_loss = {
            "id": loss_input["id"],
            "answer_tokens": len(answer_ids),
            "loss": loss_sum / len(answer_ids),
        }
        question_losses.append(question_loss)
        print(
            f"{number}/{len(loss_inputs)} {loss_input['id']} "
            f"loss {question_loss['loss']:.4f}",
            flush=True,
        )
    return question_losses


# 입력 뒤에 정답을 붙여 한 번 계산하고, 정답 토큰들의 음의 로그 확률 합을 돌려준다.
# 예: 정답이 12토큰이면 그 12개 위치의 loss를 더한 값이다.
def _sum_answer_loss(model, prompt_ids: list[int], answer_ids: list[int]) -> float:
    import torch  # Colab에만 있다

    input_ids = torch.tensor([prompt_ids + answer_ids], device=model.device)
    with torch.inference_mode():
        logits = model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            use_cache=False,
        ).logits
    if logits.shape[1] != input_ids.shape[1]:
        raise EvaluationError("모델이 모든 위치의 logits를 돌려주지 않았다")
    # 위치 i의 logits가 i+1번째 토큰을 맞힌다. 그래서 정답 바로 앞 위치부터 쓴다
    answer_logits = logits[0, len(prompt_ids) - 1 : -1].float()
    answer_targets = input_ids[0, len(prompt_ids) :]
    loss_sum = torch.nn.functional.cross_entropy(
        answer_logits, answer_targets, reduction="sum"
    )
    return loss_sum.item()


# 잰 조건에 문항 수·정답 토큰 수·전체 loss·문항별 loss를 붙여 결과 한 벌을 만든다.
# 예: measure_answer_loss가 결과 json을 쓰기 직전에 부른다.
def _build_loss_result(loss_conditions: dict, question_losses: list[dict]) -> dict:
    answer_token_counts = [
        question_loss["answer_tokens"] for question_loss in question_losses
    ]
    return {
        **loss_conditions,
        "questions": len(question_losses),
        "answer_tokens": sum(answer_token_counts),
        "loss": _average_answer_loss(question_losses),
        "question_losses": question_losses,
    }


# 문항별 평균 loss를 정답 토큰 수로 가중해 전체 평균을 돌려준다.
# 예: 10토큰 loss 1.0과 30토큰 loss 2.0이면 (10 + 60) / 40 = 1.75다.
def _average_answer_loss(question_losses: list[dict]) -> float:
    # 학습 loss와 같은 눈금으로 보려고 문항 평균이 아니라 토큰 평균을 쓴다
    total_tokens = sum(
        question_loss["answer_tokens"] for question_loss in question_losses
    )
    total_loss = sum(
        question_loss["loss"] * question_loss["answer_tokens"]
        for question_loss in question_losses
    )
    return total_loss / total_tokens


# 결과를 화면에 찍을 한 줄로 만든다.
# 예: "loss 0.8123 · 237문항 · 정답 15,431토큰 · loss/dev-jr-base.json"
def _summarize_loss(loss_result: dict, output_path: Path) -> str:
    return (
        f"loss {loss_result['loss']:.4f} · {loss_result['questions']}문항 · "
        f"정답 {loss_result['answer_tokens']:,}토큰 · {output_path}"
    )


# ---------------------------------------------------------------- 파일 읽기·쓰기


# 답 파일 옆 실행 기록 경로를 돌려준다.
# 예: dev-base.jsonl → dev-base.run.json.
def _to_manifest_path(answers_path: Path) -> Path:
    return answers_path.with_name(answers_path.stem + ".run.json")


# 파일 바이트의 sha256을 돌려준다. 파일이 없으면 멈춘다.
# 예: 시험지·배정표·어댑터가 적어 둔 것과 같은지 볼 때.
def _hash_file(path: Path) -> str:
    try:
        return community_inputs.sha256(path)
    except OSError as error:
        raise EvaluationError(f"{path}를 읽지 못했다({error})") from error


# UTF-8 글자의 sha256을 돌려준다.
# 예: 판정 시트에서 문항마다 모델 순서를 섞는 열쇠를 만들 때.
def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# UTF-8 jsonl을 읽는다. 끝나지 않은 줄이 있으면 멈춘다.
# 예: 시험지·답 파일을 읽을 때.
def _read_jsonl(path: Path) -> list[dict]:
    try:
        # splitlines()는 답에 든 U+2028 같은 글자에서도 줄을 나눠서 \n으로만 나눈다
        lines = path.read_text(encoding="utf-8").split("\n")
        return [json.loads(line) for line in lines if line.strip()]
    except (OSError, ValueError) as error:
        raise EvaluationError(f"{path}를 읽지 못했다({error})") from error


# UTF-8 json을 읽는다.
# 예: 실행 기록(.run.json)을 읽을 때.
def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise EvaluationError(f"{path}를 읽지 못했다({error})") from error


# 운영체제와 상관없이 LF·UTF-8 json으로 쓴다.
# 예: 실행 기록(.run.json)을 쓰거나 세션을 덧붙일 때.
def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


# 판정 시트 CSV를 읽는다. 스프레드시트가 붙인 BOM은 떼고, 빠진 열이 있으면 멈춘다.
# 예: 구글 시트에서 내려받은 review.csv를 집계할 때.
def _read_csv(csv_path: Path, columns: tuple[str, ...]) -> list[dict]:
    try:
        with csv_path.open(encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            csv_rows = list(reader)
            column_names = reader.fieldnames or []
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise EvaluationError(
            f"{csv_path}를 읽지 못했다. UTF-8 CSV로 저장했는지 본다({error})"
        ) from error
    missing_columns = [column for column in columns if column not in column_names]
    if missing_columns:
        raise EvaluationError(f"{csv_path}에 {', '.join(missing_columns)} 열이 없다")
    return csv_rows


# 엑셀에서도 한글이 깨지지 않게 BOM을 붙인 UTF-8 CSV로 쓴다.
# 예: review.csv·review-personas.csv·review-key.csv를 만들 때.
def _write_csv(csv_path: Path, columns: tuple[str, ...], csv_rows: list[dict]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(csv_rows)


# ---------------------------------------------------------------- 명령줄


# generate·review-sheet·tally·loss 네 명령의 인자를 정의한다.
# 예: main이 명령줄을 읽기 전에 부른다.
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="3인 SFT 비교 평가 (dev·test 공용)")
    commands = parser.add_subparsers(dest="command", required=True)
    _add_generate_arguments(commands.add_parser("generate", help="Colab에서 답 생성"))
    _add_review_arguments(commands.add_parser("review-sheet", help="판정 시트 만들기"))
    _add_tally_arguments(commands.add_parser("tally", help="판정 집계"))
    _add_loss_arguments(commands.add_parser("loss", help="Colab에서 정답 loss 재기"))
    return parser


# generate 명령 인자를 더한다.
# 예: --split dev --sheet 시험지 --sheet-sha256 값 --model base --answers 답 파일
def _add_generate_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--split", choices=("dev", "final"), required=True)
    parser.add_argument("--sheet", type=Path, required=True, help="시험지 jsonl")
    parser.add_argument(
        "--sheet-sha256", required=True, help="첫 평가 전에 연구 스펙 3절에 적은 값"
    )
    parser.add_argument("--model", required=True, help="비교표 모델 이름. 예: base")
    parser.add_argument("--adapter", type=Path, help="드라이브 adapter 폴더. 없으면 기본 모델")
    parser.add_argument("--answers", type=Path, required=True, help="답을 덧붙일 jsonl")
    _add_prompt_argument(parser)


# review-sheet 명령 인자를 더한다.
# 예: --split dev --sheet 시험지 --answers 답1 답2 --output-dir 폴더
def _add_review_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--split", choices=("dev", "final"), required=True)
    parser.add_argument("--sheet", type=Path, required=True, help="답을 만든 시험지 jsonl")
    parser.add_argument("--answers", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="시트를 쓸 폴더")
    _add_prompt_argument(parser)


# tally 명령 인자를 더한다.
# 예: --review review.csv --key review-key.csv --answers 답1 답2
def _add_tally_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--review", type=Path, required=True, help="채운 review.csv")
    parser.add_argument("--key", type=Path, required=True, help="review-key.csv")
    parser.add_argument("--answers", type=Path, nargs="+", required=True)


# loss 명령 인자를 더한다. 정답 시트는 줄마다 id·messages(system·user)·answer를 담는다.
# 예: --split dev --sheet 정답 시트 --sheet-sha256 값 --model base --output 결과.json
def _add_loss_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--split", choices=("dev", "final"), required=True)
    parser.add_argument(
        "--sheet", type=Path, required=True, help="정답 시트 jsonl (id·messages·answer)"
    )
    parser.add_argument(
        "--sheet-sha256", required=True, help="정답 시트를 만든 사람이 알려 준 값"
    )
    parser.add_argument("--model", required=True, help="비교표 모델 이름. 예: base")
    parser.add_argument("--adapter", type=Path, help="드라이브 adapter 폴더. 없으면 기본 모델")
    parser.add_argument(
        "--output", type=Path, required=True, help="결과 json. 이미 있으면 멈춘다"
    )


# community.yaml v5 사본 경로 인자를 더한다.
# 예: 저장소 파일이 v6으로 바뀐 뒤 --prompt community-v5.yaml
def _add_prompt_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--prompt",
        type=Path,
        default=community_inputs.PROMPT,
        help="community.yaml v5 사본. 저장소 파일이 바뀌었을 때만 넘긴다",
    )


# 고른 명령 하나를 실행한다.
# 예: main이 인자를 읽은 뒤 부른다.
def _run_command(arguments: argparse.Namespace) -> None:
    if arguments.command == "generate":
        generate_answers(
            arguments.split,
            arguments.sheet,
            arguments.sheet_sha256,
            arguments.model,
            arguments.adapter,
            arguments.answers,
            arguments.prompt,
        )
        return
    if arguments.command == "review-sheet":
        write_review_sheet(
            arguments.split,
            arguments.sheet,
            arguments.answers,
            arguments.output_dir,
            arguments.prompt,
        )
        return
    if arguments.command == "loss":
        measure_answer_loss(
            arguments.split,
            arguments.sheet,
            arguments.sheet_sha256,
            arguments.model,
            arguments.adapter,
            arguments.output,
        )
        return
    print(tally_judgments(arguments.review, arguments.key, arguments.answers))


if __name__ == "__main__":
    main()
