"""evaluation.py 검사: 시험지 봉인, 이어 하기, 판정 시트, 판정 집계, 정답 loss.
Windows에서는 python -X utf8 -m pytest로 돌린다(팀 데이터를 UTF-8로 읽어야 한다)."""

import csv
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from research.evaluation import community_inputs, evaluation
from research.evaluation.evaluation import EvaluationError
from research.evaluation.questions import evaluation_questions
from scripts.freeze_splits import DATA, read_rows

BUILT_DEV_SHEET = Path("outputs/community-eval/dev-gold.jsonl")
BUILT_DEV_SHEET_SHA256 = (
    "77160923753eb5b82a94fa2abfb4b30916a63de1aff3ddf482de69a9a5c7d4db"
)
MODEL_NAMES = ("base", "rft", "sentence", "raft")


# 정답 지문만 넣은 dev 시험지를 팀원 도구(community_inputs)의 함수로 한 번 만든다.
# 예: 토크나이저 없이도 돌도록 입력 토큰 수는 0으로 둔다.
@pytest.fixture(scope="session")
def dev_sheet(tmp_path_factory) -> tuple[Path, str]:
    sheet_path = tmp_path_factory.mktemp("sheet") / "dev-gold.jsonl"
    community_inputs.write_jsonl(sheet_path, build_gold_sheet_rows("dev"))
    return sheet_path, community_inputs.sha256(sheet_path)


# ---------------------------------------------------------------- 시험지 봉인


# 정답 지문만 넣은 시험지는 봉인 검사를 통과한다.
# 예: community_inputs 규칙으로 만든 시험지를 그대로 넘길 때.
def test_gold_sheet_passes_seal_check(dev_sheet):
    sheet_path, sheet_sha256 = dev_sheet

    sheet_rows = evaluation.load_sealed_sheet("dev", sheet_path, sheet_sha256)

    assert len(sheet_rows) == 315


# 실제로 만든 dev 시험지(sha256 77160923…)도 봉인 검사를 통과한다.
# 예: community_inputs --split dev로 시험지를 만든 컴퓨터에서만 돈다.
@pytest.mark.skipif(not BUILT_DEV_SHEET.exists(), reason="dev 시험지를 만들지 않았다")
def test_built_dev_sheet_passes_seal_check():
    sheet_rows = evaluation.load_sealed_sheet(
        "dev", BUILT_DEV_SHEET, BUILT_DEV_SHEET_SHA256
    )

    assert len(sheet_rows) == 315


# 시험지 sha256이 적어 둔 값과 다르면 멈춘다.
# 예: 시험지를 다시 만들고 예전 sha256을 넘겼을 때.
def test_seal_check_stops_when_sha256_differs(dev_sheet):
    sheet_path, _ = dev_sheet

    with pytest.raises(EvaluationError, match="sha256"):
        evaluation.load_sealed_sheet("dev", sheet_path, "0" * 64)


# 분할 이름을 test로 넘기면 final로 쓰라고 알려 준다.
# 예: 스펙이 test라고 부르는 분할을 그대로 넘겼을 때.
def test_seal_check_tells_to_use_final_for_test(dev_sheet):
    sheet_path, sheet_sha256 = dev_sheet

    with pytest.raises(EvaluationError, match="final"):
        evaluation.load_sealed_sheet("test", sheet_path, sheet_sha256)


# 시험지 페르소나가 배정표와 다르면 멈춘다.
# 예: 시험지를 직접 만들다 다른 페르소나를 붙였을 때.
def test_seal_check_stops_when_persona_differs_from_assignment(tmp_path, dev_sheet):
    sheet_rows = read_sheet(dev_sheet)
    personas = load_version_5_prompt()["personas"]
    sheet_rows[0]["persona"] = next(
        persona for persona in personas if persona != sheet_rows[0]["persona"]
    )
    sheet_path, sheet_sha256 = write_sheet(tmp_path, sheet_rows)

    with pytest.raises(EvaluationError, match="배정표"):
        evaluation.load_sealed_sheet("dev", sheet_path, sheet_sha256)


# 시험지 문항 순서가 분할과 다르면 멈춘다.
# 예: 시험지 줄을 정렬해서 저장했을 때.
def test_seal_check_stops_when_rows_are_reordered(tmp_path, dev_sheet):
    sheet_rows = read_sheet(dev_sheet)
    sheet_rows[0], sheet_rows[1] = sheet_rows[1], sheet_rows[0]
    sheet_path, sheet_sha256 = write_sheet(tmp_path, sheet_rows)

    with pytest.raises(EvaluationError, match="순서"):
        evaluation.load_sealed_sheet("dev", sheet_path, sheet_sha256)


# evidence에 정답 지문이 없으면 멈춘다.
# 예: 방해 지문만 넣고 정답 지문을 빠뜨렸을 때.
def test_seal_check_stops_when_gold_passage_is_missing(tmp_path, dev_sheet):
    sheet_rows = read_sheet(dev_sheet)
    distractor = find_document_passage("dev", skip=sheet_rows[0])
    sheet_rows[0] = rebuild_row(sheet_rows[0], [distractor])
    sheet_path, sheet_sha256 = write_sheet(tmp_path, sheet_rows)

    with pytest.raises(EvaluationError, match="정답 지문"):
        evaluation.load_sealed_sheet("dev", sheet_path, sheet_sha256)


# 같은 분할 문서의 일부를 방해 지문으로 더하면 통과한다.
# 예: dev 문서 조각을 정답 지문 앞에 넣은 RAFT 시험지.
def test_seal_check_accepts_distractor_chunk_from_same_split(tmp_path, dev_sheet):
    sheet_rows = read_sheet(dev_sheet)
    title, context = find_document_passage("dev", skip=sheet_rows[0])
    gold_passages = evaluation._to_passages(sheet_rows[0])
    distractor_chunk = (title, context[: len(context) // 2])
    sheet_rows[0] = rebuild_row(sheet_rows[0], [distractor_chunk, *gold_passages])
    sheet_path, sheet_sha256 = write_sheet(tmp_path, sheet_rows)

    sealed_rows = evaluation.load_sealed_sheet("dev", sheet_path, sheet_sha256)

    assert len(evaluation._to_passages(sealed_rows[0])) == 2


# 다른 분할(test) 문서를 방해 지문으로 넣으면 멈춘다.
# 예: corpus 전체에서 방해 지문을 뽑아 test 문서가 dev 시험지에 섞였을 때.
def test_seal_check_stops_when_distractor_comes_from_other_split(tmp_path, dev_sheet):
    sheet_rows = read_sheet(dev_sheet)
    gold_passages = evaluation._to_passages(sheet_rows[0])
    final_passage = find_document_passage("final", skip=sheet_rows[0])
    sheet_rows[0] = rebuild_row(sheet_rows[0], [*gold_passages, final_passage])
    sheet_path, sheet_sha256 = write_sheet(tmp_path, sheet_rows)

    with pytest.raises(EvaluationError, match="S2 지문"):
        evaluation.load_sealed_sheet("dev", sheet_path, sheet_sha256)


# 시스템 지시문이 v5 형식과 다르면 멈춘다.
# 예: 시험지의 지시문에 문장을 덧붙였을 때.
def test_seal_check_stops_when_system_prompt_is_edited(tmp_path, dev_sheet):
    sheet_rows = read_sheet(dev_sheet)
    sheet_rows[0]["messages"][0]["content"] += " 짧게 답해라."
    sheet_path, sheet_sha256 = write_sheet(tmp_path, sheet_rows)

    with pytest.raises(EvaluationError, match="형식"):
        evaluation.load_sealed_sheet("dev", sheet_path, sheet_sha256)


# 줄바꿈만 CRLF로 다른 community.yaml 사본도 v5로 인정한다.
# 예: Windows(autocrlf)로 받은 저장소에서 시험지를 점검할 때.
def test_prompt_copy_with_windows_line_endings_is_accepted(tmp_path, dev_sheet):
    sheet_path, sheet_sha256 = dev_sheet
    prompt_copy = tmp_path / "community-v5.yaml"
    prompt_copy.write_bytes(read_prompt_bytes_with_lf().replace(b"\n", b"\r\n"))

    sheet_rows = evaluation.load_sealed_sheet(
        "dev", sheet_path, sheet_sha256, prompt_copy
    )

    assert len(sheet_rows) == 315


# v5가 아닌 community.yaml은 거절한다.
# 예: 저장소 파일이 v6으로 바뀐 뒤 그대로 평가하려 할 때.
def test_prompt_other_than_version_5_is_rejected(tmp_path, dev_sheet):
    sheet_path, sheet_sha256 = dev_sheet
    prompt_copy = tmp_path / "community-v6.yaml"
    prompt_bytes = read_prompt_bytes_with_lf()
    prompt_copy.write_bytes(prompt_bytes.replace(b"version: 5", b"version: 6"))

    with pytest.raises(EvaluationError, match="v5"):
        evaluation.load_sealed_sheet("dev", sheet_path, sheet_sha256, prompt_copy)


# ---------------------------------------------------------------- 실행 환경


# L4와 스펙 고정 버전이면 문제가 없다.
# 예: 학습 노트북이 만든 환경에서 생성을 시작할 때.
def test_environment_check_passes_on_l4_with_pinned_packages():
    problems = evaluation._find_environment_problems(
        "NVIDIA L4", evaluation.PINNED_PACKAGES
    )

    assert problems == []


# GPU와 패키지가 스펙과 다르면 다른 점을 모두 알려 준다. torch의 빌드 표시는 무시한다.
# 예: L4 대신 A100에 Colab 기본 transformers로 돌리려 할 때.
def test_environment_check_lists_gpu_and_package_differences():
    installed_versions = {
        **evaluation.PINNED_PACKAGES,
        "transformers": "4.57.1",
        "torch": "2.8.0+cu128",
    }

    problems = evaluation._find_environment_problems(
        "NVIDIA A100-SXM4-40GB", installed_versions
    )

    assert problems == [
        "GPU NVIDIA A100-SXM4-40GB(L4가 아니다)",
        "transformers 4.57.1(학습은 4.56.2)",
    ]


# ---------------------------------------------------------------- 이어 하기


# 이미 답한 문항은 건너뛴다.
# 예: Colab이 끊긴 뒤 같은 명령을 다시 실행했을 때.
def test_resume_skips_answered_questions(tmp_path, dev_sheet):
    sheet_rows = read_sheet(dev_sheet)
    answers_path = tmp_path / "dev-base.jsonl"
    write_lines(answers_path, [build_answer_row(sheet_rows[0], "base", "답")])

    pending_rows = evaluation._find_pending_rows(sheet_rows, answers_path)

    pending_ids = [row["id"] for row in pending_rows]
    assert pending_ids == [row["id"] for row in sheet_rows[1:]]


# 쓰다 끊긴 마지막 줄은 지우고 그 문항을 다시 만든다.
# 예: 답을 저장하는 도중에 Colab 런타임이 끊겼을 때.
def test_resume_drops_half_written_last_line_and_regenerates_it(tmp_path, dev_sheet):
    sheet_rows = read_sheet(dev_sheet)
    answers_path = tmp_path / "dev-base.jsonl"
    complete_line = to_json_line(build_answer_row(sheet_rows[0], "base", "답"))
    half_line = to_json_line(build_answer_row(sheet_rows[1], "base", "한글 답"))
    answers_path.write_bytes(complete_line.encode() + half_line.encode()[:-6])

    evaluation._drop_partial_last_line(answers_path)
    pending_rows = evaluation._find_pending_rows(sheet_rows, answers_path)

    assert pending_rows[0]["id"] == sheet_rows[1]["id"]
    assert answers_path.read_text(encoding="utf-8") == complete_line


# 답 파일에 같은 문항이 두 번 있으면 멈춘다.
# 예: 답 파일 두 개를 손으로 이어 붙였을 때.
def test_resume_stops_when_answers_have_duplicates(tmp_path, dev_sheet):
    sheet_rows = read_sheet(dev_sheet)
    answers_path = tmp_path / "dev-base.jsonl"
    write_lines(answers_path, [build_answer_row(sheet_rows[0], "base", "답")] * 2)

    with pytest.raises(EvaluationError, match="중복"):
        evaluation._find_pending_rows(sheet_rows, answers_path)


# 이어 갈 때 실행 조건이 처음과 다르면 멈춘다.
# 예: 같은 답 파일에 다른 시험지로 이어 쓰려 할 때.
def test_resume_stops_when_run_settings_change(tmp_path, dev_sheet):
    _, sheet_sha256 = dev_sheet
    answers_path = tmp_path / "dev-base.jsonl"
    run_settings = evaluation._build_run_settings("dev", sheet_sha256, "base", None)
    evaluation._save_or_check_manifest(answers_path, run_settings)
    changed_settings = {**run_settings, "sheet_sha256": "0" * 64}

    with pytest.raises(EvaluationError, match="조건"):
        evaluation._save_or_check_manifest(answers_path, changed_settings)


# 답에 U+2028 같은 줄 구분 글자가 있어도 한 줄로 읽는다.
# 예: 모델이 LINE SEPARATOR 글자를 섞어 답했을 때.
def test_answer_with_line_separator_character_reads_back_as_one_row(
    tmp_path, dev_sheet
):
    sheet_rows = read_sheet(dev_sheet)
    answers_path = tmp_path / "dev-base.jsonl"
    answer = "첫 줄\u2028둘째 줄\u0085셋째"
    write_lines(answers_path, [build_answer_row(sheet_rows[0], "base", answer)])

    answer_rows = evaluation._read_jsonl(answers_path)

    assert len(answer_rows) == 1
    assert answer_rows[0]["answer"] == answer


# 끝 토큰 두 개 중 무엇으로 끝나도 eos, 아니면 출력 한도에서 잘린 것이다.
# 예: 답이 512토큰에서 잘렸는지 답 파일에 남길 때.
def test_stop_reason_tells_eos_from_output_limit():
    eos_token_ids = [151645, 151643]

    assert evaluation._find_stop_reason([5, 151645], eos_token_ids) == "eos"
    assert evaluation._find_stop_reason([5, 151643], eos_token_ids) == "eos"
    assert evaluation._find_stop_reason([5, 6], eos_token_ids) == "max_new_tokens"


# ---------------------------------------------------------------- 판정 시트


# 판정 시트에는 모델 이름과 페르소나가 없고, 답마다 한 줄이다.
# 예: 판정자가 어느 모델·페르소나의 답인지 모르고 채점하게 할 때.
def test_review_sheet_hides_models_and_personas(tmp_path, dev_sheet):
    answers_paths = write_four_answer_files(tmp_path, dev_sheet)

    make_review_sheet(tmp_path, dev_sheet, answers_paths)

    review_rows = read_csv(tmp_path / "review" / "review.csv")
    key_rows = read_csv(tmp_path / "review" / "review-key.csv")
    assert len(review_rows) == len(key_rows) == 315 * 4
    assert "model" not in review_rows[0]
    assert "persona" not in review_rows[0]
    assert {row["label"] for row in review_rows} == {"A", "B", "C", "D"}
    assert sorted(row["model"] for row in key_rows[:4]) == sorted(MODEL_NAMES)


# 페르소나 시트는 판정 시트와 줄 순서가 같다.
# 예: 정확성·입력 근거를 다 채운 뒤 옆에 붙여 말투를 판정할 때.
def test_persona_sheet_lines_up_with_review_sheet(tmp_path, dev_sheet):
    answers_paths = write_four_answer_files(tmp_path, dev_sheet)

    make_review_sheet(tmp_path, dev_sheet, answers_paths)

    review_rows = read_csv(tmp_path / "review" / "review.csv")
    persona_rows = read_csv(tmp_path / "review" / "review-personas.csv")
    assert to_positions(persona_rows) == to_positions(review_rows)
    assert persona_rows[0]["persona"] == read_sheet(dev_sheet)[0]["persona"]
    assert persona_rows[0]["instruction"]


# 문항마다 모델 순서가 다르게 섞인다.
# 예: A가 늘 기본 모델이라고 판정자가 짐작하지 못하게 할 때.
def test_review_sheet_order_differs_between_questions(tmp_path, dev_sheet):
    answers_paths = write_four_answer_files(tmp_path, dev_sheet)

    make_review_sheet(tmp_path, dev_sheet, answers_paths)

    key_rows = read_csv(tmp_path / "review" / "review-key.csv")
    model_orders = set()
    for start in range(0, len(key_rows), 4):
        model_orders.add(tuple(row["model"] for row in key_rows[start : start + 4]))
    assert len(model_orders) > 1


# 판정 시트가 이미 있으면 덮어쓰지 않고 멈춘다.
# 예: 채점을 시작한 뒤 같은 명령을 다시 실행했을 때.
def test_review_sheet_does_not_overwrite_filled_sheet(tmp_path, dev_sheet):
    answers_paths = write_four_answer_files(tmp_path, dev_sheet)
    make_review_sheet(tmp_path, dev_sheet, answers_paths)

    with pytest.raises(EvaluationError, match="덮어쓰지"):
        make_review_sheet(tmp_path, dev_sheet, answers_paths)


# 답이 빠진 답 파일이 있으면 판정 시트를 만들지 않는다.
# 예: 생성이 끝나기 전에 답 파일을 내려받았을 때.
def test_review_sheet_stops_when_answers_are_incomplete(tmp_path, dev_sheet):
    answers_paths = write_four_answer_files(tmp_path, dev_sheet)
    lines = answers_paths[1].read_text(encoding="utf-8").splitlines()
    answers_paths[1].write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

    with pytest.raises(EvaluationError, match="누락"):
        make_review_sheet(tmp_path, dev_sheet, answers_paths)


# 기본 모델 답이 없으면 판정을 시작하기 전에 멈춘다.
# 예: 답 파일을 넘기다 기본 모델 파일을 빠뜨렸을 때.
def test_review_sheet_stops_before_judging_without_base_model(tmp_path, dev_sheet):
    answers_paths = write_four_answer_files(tmp_path, dev_sheet)

    with pytest.raises(EvaluationError, match="기본 모델"):
        make_review_sheet(tmp_path, dev_sheet, answers_paths[1:])


# 같은 어댑터로 만든 답 파일이 둘이면 멈춘다.
# 예: 한 어댑터를 모델 이름만 바꿔 두 번 돌렸을 때.
def test_review_sheet_stops_when_same_adapter_is_used_twice(tmp_path, dev_sheet):
    answers_paths = write_four_answer_files(
        tmp_path, dev_sheet, adapter_bytes={"raft": b"rft"}
    )

    with pytest.raises(EvaluationError, match="같은 어댑터"):
        make_review_sheet(tmp_path, dev_sheet, answers_paths)


# 두 답 파일의 실행 기록이 서로 바뀌면 멈춘다.
# 예: 답 파일을 내려받다 .run.json 이름이 엇갈렸을 때.
def test_review_sheet_stops_when_manifests_are_swapped(tmp_path, dev_sheet):
    answers_paths = write_four_answer_files(tmp_path, dev_sheet)
    rft_manifest = evaluation._to_manifest_path(answers_paths[1])
    raft_manifest = evaluation._to_manifest_path(answers_paths[3])
    rft_text = rft_manifest.read_text(encoding="utf-8")
    raft_text = raft_manifest.read_text(encoding="utf-8")
    rft_manifest.write_text(raft_text, encoding="utf-8")
    raft_manifest.write_text(rft_text, encoding="utf-8")

    with pytest.raises(EvaluationError, match="실행 기록"):
        make_review_sheet(tmp_path, dev_sheet, answers_paths)


# 실행 기록에서 값이 빠지면 알 수 없는 오류 대신 빠진 값을 알려 준다.
# 예: 실행 기록을 손으로 고치다 split을 지웠을 때.
def test_review_sheet_stops_when_manifest_lost_a_key(tmp_path, dev_sheet):
    answers_paths = write_four_answer_files(tmp_path, dev_sheet)
    manifest_path = evaluation._to_manifest_path(answers_paths[0])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["split"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(EvaluationError, match="split"):
        make_review_sheet(tmp_path, dev_sheet, answers_paths)


# ---------------------------------------------------------------- 판정 집계


# 집계 수가 손으로 센 값과 같다.
# 예: base는 채점 대상 앞 10문항, sentence는 5~11번째를 틀리게 채점했을 때.
def test_tally_counts_match_hand_counted_judgments(tmp_path, dev_sheet):
    answers_paths = write_four_answer_files(tmp_path, dev_sheet)
    make_review_sheet(tmp_path, dev_sheet, answers_paths)
    scored_ids = find_scored_ids(dev_sheet)
    failing_ids = {
        "base": set(scored_ids[:10]),
        "rft": set(),
        "sentence": set(scored_ids[5:12]),
        "raft": set(scored_ids[:3]),
    }
    fill_review_sheet(tmp_path / "review", failing_ids)

    tables = tally(tmp_path, answers_paths)

    assert "| dev | base (기본 모델) | 227/237 | 237/237 | 227/237 | 0 | 315/315 |" in tables
    assert "| dev | sentence | 230/237 | 237/237 | 230/237 | 0 | 315/315 |" in tables
    # sentence는 base가 틀린 0~9 중 5~9를 맞히지 못하고 10~11을 새로 틀린다
    assert "| dev | sentence | 5 | 225 | 5 | 2 |" in tables
    assert "| dev | rft | 10 | 227 | 0 | 0 |" in tables
    assert "| dev | base | 0 | 0 | 10 |" in tables


# 모델끼리 통과가 갈린 문항을 두 번째 검수 대상으로 알려 준다.
# 예: base가 0~9, sentence가 5~11번째를 틀리면 0~11번째 12문항이 대상이다.
def test_tally_lists_questions_where_models_disagree(tmp_path, dev_sheet):
    answers_paths = write_four_answer_files(tmp_path, dev_sheet)
    make_review_sheet(tmp_path, dev_sheet, answers_paths)
    scored_ids = find_scored_ids(dev_sheet)
    failing_ids = {
        **no_failures(),
        "base": set(scored_ids[:10]),
        "sentence": set(scored_ids[5:12]),
    }
    fill_review_sheet(tmp_path / "review", failing_ids)

    tables = tally(tmp_path, answers_paths)

    expected_ids = ", ".join(scored_ids[:12])
    assert f"갈린 문항) 12개: {expected_ids}" in tables


# 정답 지문을 넣었는데 검색 근거 부족·근거 누락이 나오면 경고한다.
# 예: 판정자가 출력 한도에서 잘린 답을 근거 누락으로 적었을 때.
def test_tally_warns_when_sheet_error_causes_appear(tmp_path, dev_sheet):
    answers_paths = write_four_answer_files(tmp_path, dev_sheet)
    make_review_sheet(tmp_path, dev_sheet, answers_paths)
    scored_ids = find_scored_ids(dev_sheet)
    failing_ids = {**no_failures(), "base": set(scored_ids[:2])}
    fill_review_sheet(tmp_path / "review", failing_ids, error_cause="근거 누락")

    tables = tally(tmp_path, answers_paths)

    assert "경고: 검색 근거 부족 · 근거 누락가 2건이다" in tables


# BOM 없이 CRLF로 내보낸 시트도 읽는다.
# 예: 구글 시트에서 CSV로 내려받았을 때.
def test_tally_reads_sheet_exported_without_bom_and_with_crlf(tmp_path, dev_sheet):
    answers_paths = write_four_answer_files(tmp_path, dev_sheet)
    make_review_sheet(tmp_path, dev_sheet, answers_paths)
    fill_review_sheet(
        tmp_path / "review", no_failures(), encoding="utf-8", line_end="\r\n"
    )

    tables = tally(tmp_path, answers_paths)

    assert "| dev | rft | 0 | 237 | 0 | 0 |" in tables


# 말투 칸이 비면 멈춘다.
# 예: 정확성만 채우고 말투 판정을 빠뜨렸을 때.
def test_tally_stops_when_tone_is_blank(tmp_path, dev_sheet):
    answers_paths = write_four_answer_files(tmp_path, dev_sheet)
    make_review_sheet(tmp_path, dev_sheet, answers_paths)
    fill_review_sheet(tmp_path / "review", no_failures(), edit=blank_first_tone)

    with pytest.raises(EvaluationError, match="tone"):
        tally(tmp_path, answers_paths)


# 채점 제외 문항에 정확성을 적으면 멈춘다.
# 예: dry_joker 문항까지 채점했을 때.
def test_tally_stops_when_unscored_answer_is_judged(tmp_path, dev_sheet):
    answers_paths = write_four_answer_files(tmp_path, dev_sheet)
    make_review_sheet(tmp_path, dev_sheet, answers_paths)
    fill_review_sheet(tmp_path / "review", no_failures(), edit=judge_first_unscored)

    with pytest.raises(EvaluationError, match="채점 제외"):
        tally(tmp_path, answers_paths)


# 통과하지 못한 답에 오답 원인이 없으면 멈춘다.
# 예: 입력 근거를 X로 바꾸고 오답 원인을 빠뜨렸을 때.
def test_tally_stops_when_failed_answer_has_no_error_cause(tmp_path, dev_sheet):
    answers_paths = write_four_answer_files(tmp_path, dev_sheet)
    make_review_sheet(tmp_path, dev_sheet, answers_paths)
    fill_review_sheet(
        tmp_path / "review", no_failures(), edit=fail_first_scored_without_cause
    )

    with pytest.raises(EvaluationError, match="error_cause"):
        tally(tmp_path, answers_paths)


# 빈 답에 O를 주면 멈춘다.
# 예: 모델이 아무것도 생성하지 않은 문항을 통과로 적었을 때.
def test_tally_stops_when_empty_answer_is_marked_pass(tmp_path, dev_sheet):
    answers_paths = write_four_answer_files(
        tmp_path, dev_sheet, empty_answer_model="raft"
    )
    make_review_sheet(tmp_path, dev_sheet, answers_paths)
    fill_review_sheet(tmp_path / "review", no_failures())

    with pytest.raises(EvaluationError, match="빈 답"):
        tally(tmp_path, answers_paths)


# 시트의 답이 답 파일과 다르면 멈춘다.
# 예: 스프레드시트가 '-'로 시작한 답을 수식 오류로 바꿨을 때.
def test_tally_stops_when_sheet_answer_was_changed(tmp_path, dev_sheet):
    answers_paths = write_four_answer_files(tmp_path, dev_sheet)
    make_review_sheet(tmp_path, dev_sheet, answers_paths)
    fill_review_sheet(tmp_path / "review", no_failures(), edit=change_first_answer)

    with pytest.raises(EvaluationError, match="답 파일과 다르다"):
        tally(tmp_path, answers_paths)


# 기본 모델 답 파일 없이 집계하면 멈춘다.
# 예: 집계 명령에 팀원 모델 답 파일만 넘겼을 때.
def test_tally_stops_without_exactly_one_base_model(tmp_path, dev_sheet):
    answers_paths = write_four_answer_files(tmp_path, dev_sheet)
    make_review_sheet(tmp_path, dev_sheet, answers_paths)
    fill_review_sheet(tmp_path / "review", no_failures())

    with pytest.raises(EvaluationError, match="기본 모델"):
        tally(tmp_path, answers_paths[1:])


# ---------------------------------------------------------------- 정답 loss


# 분할 문항을 모두 담은 정답 시트는 검사를 통과한다.
# 예: 버전마다 dev 정답 시트를 만들어 sha256과 함께 넘길 때.
def test_loss_sheet_with_every_dev_question_passes(tmp_path):
    loss_sheet_path, loss_sheet_sha256 = write_loss_sheet(
        tmp_path, build_loss_rows("dev")
    )

    loss_rows = evaluation.load_loss_sheet("dev", loss_sheet_path, loss_sheet_sha256)

    assert len(loss_rows) == 315


# loss는 채점 대상 문항만 잰다. dry_joker·claim_checker 배정 문항은 뺀다.
# 예: dev 315줄 정답 시트에서 237줄, test 100줄에서 75줄만 남길 때.
@pytest.mark.parametrize(("split", "scored_count"), [("dev", 237), ("final", 75)])
def test_loss_keeps_only_scored_questions(split, scored_count):
    loss_rows = build_loss_rows(split)

    scored_loss_rows = evaluation._choose_scored_loss_rows(split, loss_rows)

    assignment_rows = read_rows(community_inputs.ASSIGNMENTS[split])
    unscored_ids = {
        assignment_row["question_id"]
        for assignment_row in assignment_rows
        if not assignment_row["scored"]
    }
    scored_loss_ids = {loss_row["id"] for loss_row in scored_loss_rows}
    assert len(scored_loss_rows) == scored_count
    assert not unscored_ids & scored_loss_ids


# 정답 시트 sha256이 적어 둔 값과 다르면 멈춘다.
# 예: 정답 시트를 고친 뒤 예전 sha256을 넘겼을 때.
def test_loss_sheet_stops_when_sha256_differs(tmp_path):
    loss_sheet_path, _ = write_loss_sheet(tmp_path, build_loss_rows("dev"))

    with pytest.raises(EvaluationError, match="sha256"):
        evaluation.load_loss_sheet("dev", loss_sheet_path, "0" * 64)


# 문항이 하나라도 빠지면 멈춘다.
# 예: 문장으로 못 바꾼 문항을 정답 시트에서 빼 버렸을 때.
def test_loss_sheet_stops_when_question_is_missing(tmp_path):
    loss_rows = build_loss_rows("dev")[1:]
    loss_sheet_path, loss_sheet_sha256 = write_loss_sheet(tmp_path, loss_rows)

    with pytest.raises(EvaluationError, match="빠짐"):
        evaluation.load_loss_sheet("dev", loss_sheet_path, loss_sheet_sha256)


# 다른 분할 문항이 섞이면 멈춘다.
# 예: dev 정답 시트에 final 문항을 넣었을 때.
def test_loss_sheet_stops_when_question_comes_from_other_split(tmp_path):
    loss_rows = build_loss_rows("dev")
    loss_rows[0] = build_loss_rows("final")[0]
    loss_sheet_path, loss_sheet_sha256 = write_loss_sheet(tmp_path, loss_rows)

    with pytest.raises(EvaluationError, match="다른 분할"):
        evaluation.load_loss_sheet("dev", loss_sheet_path, loss_sheet_sha256)


# 정답이 비어 있으면 멈춘다.
# 예: 정답 문장을 만들다 빈 글자가 들어갔을 때.
def test_loss_sheet_stops_when_answer_is_empty(tmp_path):
    loss_rows = build_loss_rows("dev")
    loss_rows[0]["answer"] = "  "
    loss_sheet_path, loss_sheet_sha256 = write_loss_sheet(tmp_path, loss_rows)

    with pytest.raises(EvaluationError, match="answer가 비었다"):
        evaluation.load_loss_sheet("dev", loss_sheet_path, loss_sheet_sha256)


# messages에 assistant 답이 섞이면 멈춘다.
# 예: 학습 데이터처럼 정답까지 messages에 넣어 버렸을 때.
def test_loss_sheet_stops_when_messages_include_assistant_answer(tmp_path):
    loss_rows = build_loss_rows("dev")
    first_row = loss_rows[0]
    first_row["messages"].append({"role": "assistant", "content": first_row["answer"]})
    loss_sheet_path, loss_sheet_sha256 = write_loss_sheet(tmp_path, loss_rows)

    with pytest.raises(EvaluationError, match="system·user"):
        evaluation.load_loss_sheet("dev", loss_sheet_path, loss_sheet_sha256)


# 입력이나 정답이 토큰 한도를 벗어나면 모델을 올리기 전에 멈춘다.
# 예: 방해 지문으로 입력이 3,584토큰을 넘거나 정답 문장이 512토큰을 넘을 때.
@pytest.mark.parametrize(
    ("prompt_token_count", "answer_token_count", "message"),
    [
        (evaluation.MAX_INPUT_TOKENS + 1, 10, "입력"),
        (10, evaluation.MAX_OUTPUT_TOKENS + 1, "정답"),
        (10, 0, "정답"),
    ],
)
def test_loss_lengths_stop_outside_limits(
    prompt_token_count, answer_token_count, message
):
    with pytest.raises(EvaluationError, match=message):
        evaluation._check_loss_lengths(
            "train:1", prompt_token_count, answer_token_count
        )


# 전체 loss는 문항 평균이 아니라 정답 토큰 수로 가중한 평균이다.
# 예: 10토큰 loss 1.0과 30토큰 loss 2.0이면 1.75다.
def test_average_loss_weights_questions_by_answer_tokens():
    question_losses = [
        {"id": "train:1", "answer_tokens": 10, "loss": 1.0},
        {"id": "train:2", "answer_tokens": 30, "loss": 2.0},
    ]

    average_loss = evaluation._average_answer_loss(question_losses)

    assert average_loss == pytest.approx(1.75)


# 정답 loss 합은 정답 위치의 음의 로그 확률을 손으로 더한 값과 같다.
# 예: torch가 있는 컴퓨터에서만 돈다(팀 venv에는 없다).
def test_answer_loss_sum_matches_hand_computed_log_probabilities():
    torch = pytest.importorskip("torch")
    # 입력 [0, 1] 뒤 정답 [2, 3]. 위치 1이 정답 첫 토큰을, 위치 2가 둘째 토큰을 맞힌다
    logits = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 2.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [9.0, 9.0, 9.0, 9.0],
            ]
        ]
    )
    log_probabilities = torch.log_softmax(logits[0], dim=-1)
    expected_loss_sum = -(log_probabilities[1, 2] + log_probabilities[2, 3]).item()

    loss_sum = evaluation._sum_answer_loss(build_fake_model(logits), [0, 1], [2, 3])

    assert loss_sum == pytest.approx(expected_loss_sum)


# 모델이 마지막 위치의 logits만 돌려주면 멈춘다.
# 예: 생성용 설정(마지막 logits만 남기기)이 켜진 채 loss를 잴 때.
def test_answer_loss_stops_when_model_returns_only_last_logits():
    torch = pytest.importorskip("torch")
    last_position_logits = torch.zeros(1, 1, 4)

    with pytest.raises(EvaluationError, match="logits"):
        evaluation._sum_answer_loss(
            build_fake_model(last_position_logits), [0, 1], [2, 3]
        )


# ---------------------------------------------------------------- 도우미


# 팀원 도구와 같은 규칙(배정·messages)으로 정답 지문만 넣은 시험지 줄을 만든다.
# 예: dev_sheet가 한 번 부른다.
def build_gold_sheet_rows(split: str) -> list[dict]:
    prompt = load_version_5_prompt()
    questions = evaluation_questions(split)
    question_ids = [question["id"] for question in questions]
    assignment_rows = community_inputs.assign(question_ids, list(prompt["personas"]))
    corpus = {row["context_id"]: row for row in read_rows(DATA / "corpus.jsonl")}
    sheet_rows = []
    for question, assignment_row in zip(questions, assignment_rows):
        gold_document = corpus[question["context_id"]]
        gold_passage = (gold_document["doc_title"], gold_document["context"])
        persona = assignment_row["persona"]
        messages = community_inputs.messages(
            prompt, persona, question["question"], [gold_passage]
        )
        sheet_rows.append(
            {
                "id": question["id"],
                "persona": persona,
                "scored": assignment_row["scored"],
                "input_tokens": 0,
                "messages": messages,
            }
        )
    return sheet_rows


# community.yaml v5를 줄바꿈과 상관없이 읽는다.
# 예: Windows(CRLF) 저장소에서도 시험지 줄을 다시 만들 때.
def load_version_5_prompt() -> dict:
    return evaluation._load_community_prompt(community_inputs.PROMPT)


# community.yaml을 LF 줄바꿈 바이트로 읽는다.
# 예: CRLF 사본이나 v6 사본을 만들 바탕으로 쓸 때.
def read_prompt_bytes_with_lf() -> bytes:
    return community_inputs.PROMPT.read_bytes().replace(b"\r\n", b"\n")


# 고정 장치가 만든 dev 시험지 줄을 새로 읽는다. 고쳐도 다른 테스트에 번지지 않는다.
# 예: 시험지 한 줄을 고쳐 봉인 검사가 멈추는지 볼 때.
def read_sheet(dev_sheet: tuple[Path, str]) -> list[dict]:
    sheet_path, _ = dev_sheet
    return evaluation._read_jsonl(sheet_path)


# 채점 대상 문항 ID를 시험지 순서대로 돌려준다.
# 예: 앞의 몇 문항만 틀리게 채점할 때.
def find_scored_ids(dev_sheet: tuple[Path, str]) -> list[str]:
    return [row["id"] for row in read_sheet(dev_sheet) if row["scored"]]


# 고친 시험지를 팀원 도구와 같은 형식으로 쓰고 sha256을 돌려준다.
# 예: 순서를 바꾼 시험지를 봉인 검사에 넘길 때.
def write_sheet(folder: Path, sheet_rows: list[dict]) -> tuple[Path, str]:
    sheet_path = folder / "sheet.jsonl"
    community_inputs.write_jsonl(sheet_path, sheet_rows)
    return sheet_path, community_inputs.sha256(sheet_path)


# 시험지 한 줄의 지문 목록을 바꿔 community_inputs.messages()로 다시 만든다.
# 예: 방해 지문을 더한 줄을 만들 때.
def rebuild_row(sheet_row: dict, passages: list[tuple[str, str]]) -> dict:
    question = json.loads(sheet_row["messages"][1]["content"])["post"]
    messages = community_inputs.messages(
        load_version_5_prompt(), sheet_row["persona"], question, passages
    )
    return {**sheet_row, "messages": messages}


# 주어진 분할 문서 중 이 줄의 정답 문서가 아닌 지문 하나를 (제목, 지문)으로 돌려준다.
# 예: 같은 분할·다른 분할의 방해 지문을 만들 때.
def find_document_passage(split: str, skip: dict) -> tuple[str, str]:
    gold_titles = {title for title, _ in evaluation._to_passages(skip)}
    split_rows = read_rows(Path(f"data/splits/{split}.jsonl"))
    split_document_ids = {split_row["doc_id"] for split_row in split_rows}
    for document in read_rows(DATA / "corpus.jsonl"):
        is_split_document = document["doc_id"] in split_document_ids
        if is_split_document and document["doc_title"] not in gold_titles:
            return document["doc_title"], document["context"]
    raise AssertionError(f"{split} 분할에 다른 문서가 없다")


# 답 파일 한 줄을 만든다.
# 예: 이어 하기 테스트에 이미 답한 문항을 적어 둘 때.
def build_answer_row(sheet_row: dict, model_name: str, answer: str) -> dict:
    return {
        "id": sheet_row["id"],
        "model": model_name,
        "persona": sheet_row["persona"],
        "scored": sheet_row["scored"],
        "input_tokens": sheet_row["input_tokens"],
        "output_tokens": 3,
        "stop_reason": "eos",
        "answer": answer,
    }


# 답 한 줄을 줄바꿈까지 붙인 JSON 글자로 바꾼다.
# 예: 반쪽 줄을 흉내 내려고 바이트를 자를 때.
def to_json_line(answer_row: dict) -> str:
    return json.dumps(answer_row, ensure_ascii=False) + "\n"


# 줄마다 JSON 하나를 UTF-8로 쓴다.
# 예: 답 파일을 손으로 만들 때.
def write_lines(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(to_json_line(row) for row in rows), encoding="utf-8")


# 기본 모델과 어댑터 3개로 만든 것처럼 답 파일 4벌과 실행 기록을 쓴다.
# 예: 판정 시트·집계 테스트의 준비 단계.
def write_four_answer_files(
    folder: Path,
    dev_sheet: tuple[Path, str],
    empty_answer_model: str = "",
    adapter_bytes: dict[str, bytes] | None = None,
) -> list[Path]:
    _, sheet_sha256 = dev_sheet
    answers_paths = []
    for model_name in MODEL_NAMES:
        adapter_path = make_adapter(folder, model_name, adapter_bytes or {})
        answers_path = folder / f"dev-{model_name}.jsonl"
        write_manifest(answers_path, sheet_sha256, model_name, adapter_path)
        # '-'로 시작하는 줄과 줄바꿈을 넣어 스프레드시트 왕복을 흉내 낸다
        answer = f"{model_name}의 답 - 첫 줄\n둘째 줄"
        if model_name == empty_answer_model:
            answer = ""
        sheet_rows = read_sheet(dev_sheet)
        answer_rows = [build_answer_row(row, model_name, answer) for row in sheet_rows]
        write_lines(answers_path, answer_rows)
        answers_paths.append(answers_path)
    return answers_paths


# Colab에서 L4로 한 번 실행한 것처럼 실행 기록을 쓴다.
# 예: write_four_answer_files가 모델마다 부른다.
def write_manifest(
    answers_path: Path, sheet_sha256: str, model_name: str, adapter_path: Path | None
) -> None:
    run_settings = evaluation._build_run_settings(
        "dev", sheet_sha256, model_name, adapter_path
    )
    session = {
        "started_at": "2026-12-04T20:00:00+09:00",
        "gpu": "NVIDIA L4",
        "packages": evaluation.PINNED_PACKAGES,
    }
    manifest_path = evaluation._to_manifest_path(answers_path)
    evaluation._write_json(manifest_path, {**run_settings, "sessions": [session]})


# 가짜 어댑터 폴더를 만든다. 기본 모델이면 None이고, 내용이 같으면 sha256도 같다.
# 예: 같은 어댑터를 두 번 쓴 경우를 흉내 낼 때 같은 바이트를 넘긴다.
def make_adapter(
    folder: Path, model_name: str, adapter_bytes: dict[str, bytes]
) -> Path | None:
    if model_name == "base":
        return None
    adapter_path = folder / f"adapter-{model_name}"
    adapter_path.mkdir()
    content = adapter_bytes.get(model_name, model_name.encode())
    (adapter_path / "adapter_model.safetensors").write_bytes(content)
    return adapter_path


# 판정 시트 세 파일을 tmp 폴더의 review에 만든다.
# 예: 판정 시트·집계 테스트의 준비 단계.
def make_review_sheet(
    folder: Path, dev_sheet: tuple[Path, str], answers_paths: list[Path]
) -> None:
    sheet_path, _ = dev_sheet
    evaluation.write_review_sheet("dev", sheet_path, answers_paths, folder / "review")


# BOM을 떼고 CSV를 읽는다.
# 예: 판정 시트·열쇠·페르소나 시트를 볼 때.
def read_csv(csv_path: Path) -> list[dict]:
    with csv_path.open(encoding="utf-8-sig", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


# CSV 줄마다 (문항 ID, 답 기호)를 뽑는다.
# 예: 두 시트의 줄 순서가 같은지 비교할 때.
def to_positions(csv_rows: list[dict]) -> list[tuple[str, str]]:
    return [(csv_row["id"], csv_row["label"]) for csv_row in csv_rows]


# 모든 모델이 모든 문항을 통과한 판정 기준을 돌려준다.
# 예: 한 칸만 바꿔 오류를 보는 테스트의 바탕.
def no_failures() -> dict[str, set]:
    return {model_name: set() for model_name in MODEL_NAMES}


# 사람이 판정한 것처럼 칸을 채운다. failing_ids의 문항은 정확성 X와 오답 원인이다.
# 예: 집계 수를 손으로 센 값과 비교할 때.
def fill_review_sheet(
    review_dir: Path,
    failing_ids: dict[str, set],
    encoding: str = "utf-8-sig",
    line_end: str = "\n",
    edit: Callable[[list[dict]], None] | None = None,
    error_cause: str = "근거 해석 오류",
) -> None:
    review_rows = read_csv(review_dir / "review.csv")
    model_names = {
        (key_row["id"], key_row["label"]): key_row["model"]
        for key_row in read_csv(review_dir / "review-key.csv")
    }
    for review_row in review_rows:
        model_name = model_names[(review_row["id"], review_row["label"])]
        is_failing = review_row["id"] in failing_ids[model_name]
        mark_review_row(review_row, is_failing, error_cause)
    if edit is not None:
        edit(review_rows)
    review_path = review_dir / "review.csv"
    with review_path.open("w", encoding=encoding, newline="") as csv_file:
        writer = csv.DictWriter(
            csv_file, fieldnames=evaluation.REVIEW_COLUMNS, lineterminator=line_end
        )
        writer.writeheader()
        writer.writerows(review_rows)


# 판정 시트 한 줄의 칸을 채운다. 채점 대상만 정확성·입력 근거를 적는다.
# 예: fill_review_sheet가 줄마다 부른다. 통과는 소문자 o로 적어 대소문자 처리도 본다.
def mark_review_row(review_row: dict, is_failing: bool, error_cause: str) -> None:
    review_row["tone"] = "O"
    if review_row["scored"] != "채점":
        return
    review_row["accuracy"] = "X" if is_failing else "o"
    review_row["grounding"] = "O"
    review_row["error_cause"] = error_cause if is_failing else ""


# 판정 시트 폴더와 답 파일로 집계 표를 만든다.
# 예: 집계 테스트의 실행 단계.
def tally(folder: Path, answers_paths: list[Path]) -> str:
    review_dir = folder / "review"
    return evaluation.tally_judgments(
        review_dir / "review.csv", review_dir / "review-key.csv", answers_paths
    )


# 첫 줄의 말투 칸을 비운다.
# 예: 말투를 빠뜨린 판정을 흉내 낼 때.
def blank_first_tone(review_rows: list[dict]) -> None:
    review_rows[0]["tone"] = ""


# 채점 제외 문항 하나에 정확성을 적는다.
# 예: 제외 문항까지 채점한 판정을 흉내 낼 때.
def judge_first_unscored(review_rows: list[dict]) -> None:
    unscored_row = next(row for row in review_rows if row["scored"] == "제외")
    unscored_row["accuracy"] = "O"


# 채점 대상 하나를 입력 근거 X로 바꾸고 오답 원인은 비워 둔다.
# 예: 오답 원인을 빠뜨린 판정을 흉내 낼 때.
def fail_first_scored_without_cause(review_rows: list[dict]) -> None:
    scored_row = next(row for row in review_rows if row["scored"] == "채점")
    scored_row["grounding"] = "X"


# 첫 줄의 답을 스프레드시트 수식 오류처럼 바꾼다.
# 예: 시트로 옮기다 답이 망가진 경우를 흉내 낼 때.
def change_first_answer(review_rows: list[dict]) -> None:
    review_rows[0]["answer"] = "#ERROR!"


# 분할 문항마다 짧은 지시문·질문과 원래 정답 구절을 담은 정답 시트 줄을 만든다.
# 예: 정답 시트 검사 테스트가 고쳐 쓸 기본 줄.
def build_loss_rows(split: str) -> list[dict]:
    loss_rows = []
    for question in evaluation_questions(split):
        messages = [
            {"role": "system", "content": "지문만 근거로 답한다."},
            {"role": "user", "content": question["question"]},
        ]
        loss_rows.append(
            {
                "id": question["id"],
                "messages": messages,
                "answer": question["answer_text"],
            }
        )
    return loss_rows


# 정답 시트 줄을 jsonl로 쓰고 경로와 sha256을 돌려준다.
# 예: 테스트마다 고친 정답 시트를 만들 때.
def write_loss_sheet(folder: Path, loss_rows: list[dict]) -> tuple[Path, str]:
    loss_sheet_path = folder / "loss-sheet.jsonl"
    community_inputs.write_jsonl(loss_sheet_path, loss_rows)
    return loss_sheet_path, community_inputs.sha256(loss_sheet_path)


# 부르면 정해 둔 logits를 돌려주는 가짜 모델을 만든다.
# 예: 정답 loss 계산을 손으로 계산한 값과 비교할 때.
def build_fake_model(logits) -> Callable:
    # 모델처럼 불리면 정해 둔 logits를 돌려준다.
    # 예: _sum_answer_loss가 model(input_ids=…)로 부를 때.
    def fake_model(**model_inputs):
        return SimpleNamespace(logits=logits)

    fake_model.device = "cpu"
    return fake_model
