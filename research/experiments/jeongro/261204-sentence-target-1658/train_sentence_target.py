"""문장 단위 정답 SFT 학습(팀원 2). 학습 값과 정답 토큰 처리는 RFT(train_rft.py)와 같고 입력 파일 모양만 다르다.
train.jsonl 줄의 messages는 system·user뿐이라 answer를 assistant로 붙여 학습한다. 다시 실행하면 이어 간다.
--local-model은 로컬 GPU 점검용이다. unsloth 대신 transformers bf16 + peft로 돌리고 바꾼 값을 config.json에 남긴다."""

import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter
from pathlib import Path

from scripts.freeze_splits import read_rows

# 여기부터 TRAINING까지는 RFT(origin/yongseok/261204-rft의 train_rft.py)와 값이 같다.
# 세 방법은 학습 데이터만 달라야 한다.
BASE_MODEL = "unsloth/Qwen3-14B-unsloth-bnb-4bit"
BASE_REVISION = "46105e245750aad3be7fd1d81c21cb03a0e438ed"
SHARED_SFT_IDS = Path("research/training/shared-sft-ids.jsonl")
MAX_INPUT_TOKENS = 3584
MAX_NEW_TOKENS = 512
MAX_SEQ_LENGTH = 4096
LORA = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0,
    "bias": "none",
    "target_modules": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    "use_rslora": False,
    "use_gradient_checkpointing": "unsloth",
    "random_state": 42,
}
TRAINING = {
    "num_train_epochs": 1,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "learning_rate": 2e-4,
    "optim": "adamw_8bit",
    "lr_scheduler_type": "linear",
    "warmup_ratio": 0.03,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "bf16": True,
    "seed": 42,
    "data_seed": 42,
    "logging_steps": 10,
    "save_strategy": "steps",
    "save_steps": 50,
    "save_total_limit": 3,
    "eval_strategy": "no",
    "report_to": "none",
}
# 문장 단위 정답 고유 값. 정답 문장과 말투를 만드는 규칙은 build_sentence_targets.py에 있다
METHOD = {
    "name": "sentence",
    "prompt": "prompts/community.yaml v5",
    "passages": "gold_only",
    "answer": "answer_text가 든 지문 문장 + 페르소나 말투",
    "unscored_personas": "excluded",
    "fallback": "answer_text + ' [S1]' (문장을 못 쓰거나 조각이 지문에 여러 번 나올 때)",
}
# 로컬 점검에서만 바꾸는 학습 값. 로컬에는 bitsandbytes가 없어 8bit 옵티마이저를 못 쓰고,
# unsloth의 gradient checkpointing 대신 transformers 것을 켠다
LOCAL_TRAINING = {
    "optim": "adamw_torch",
    "gradient_checkpointing": True,
    "gradient_checkpointing_kwargs": {"use_reentrant": False},
}
LOCAL_LOADER = (
    "transformers AutoModelForCausalLM bf16 + peft LoraConfig (unsloth 4bit 대신)"
)
# 생성 종료 점검은 dev 채점 대상 앞 3문항으로 한다. 멈춤 토큰은 평가(evaluation.py)와 같은
# generation_config.json의 eos 두 개다
CHECK_DEV_COUNT = 3
EOS_TOKENS = ("<|im_end|>", "<|endoftext|>")


# train.jsonl로 LoRA 어댑터를 학습해 run-dir에 남기고, --check-dev가 있으면 생성 종료 점검까지 한다.
# 예: Colab 노트북 5절이 부른다. 끊긴 뒤 같은 명령을 다시 실행하면 최신 체크포인트부터 이어 간다.
def main() -> None:
    arguments = _parse_arguments()
    run_dir = arguments.run_dir
    if (run_dir / "adapter").exists():
        raise FileExistsError(
            f"{run_dir / 'adapter'}가 이미 있다. 학습이 끝난 실행이니 노트북 6절로 간다. "
            "새로 학습하려면 1절 run_name을 바꾼다"
        )
    train_rows = load_train(arguments.train)
    # 학습이 다 끝난 뒤에 dev 파일 문제를 알면 늦어서, 모델을 올리기 전에 읽는다
    check_dev_rows = (
        load_check_dev_rows(arguments.check_dev) if arguments.check_dev else []
    )
    training_values = _build_training_values(arguments)
    _save_or_check_config(
        run_dir, _build_config(arguments, train_rows, training_values)
    )
    model, tokenizer = _load_model(arguments.local_model)
    examples = [to_example(tokenizer, train_row) for train_row in train_rows]
    _print_first_answer(tokenizer, train_rows[0]["id"], examples)
    train_log = _train(model, examples, run_dir, training_values)
    _save_adapter_and_log(model, tokenizer, run_dir, train_log)
    if not check_dev_rows:
        return
    is_local = arguments.local_model is not None
    train_log["generation_check"] = _generate_dev_answers(
        model, tokenizer, check_dev_rows, is_local
    )
    _print_generation_end_check(train_log["generation_check"])
    _write_json(run_dir / "train_log.json", train_log)


# train.jsonl을 읽어, 공용 1,658문항 안의 채점 대상 문항이 한 번씩만 들었는지 보고 돌려준다. 어긋나면 ValueError다.
# 예: 14B 모델을 올리기 전에 학습 파일을 싸게 점검할 때.
def load_train(train_path: Path) -> list[dict]:
    train_rows = read_rows(train_path)
    if not train_rows:
        raise ValueError(f"{train_path}가 비었다")
    _check_question_ids(train_rows)
    for train_row in train_rows:
        _check_train_row(train_row)
    return train_rows


# dev 파일에서 채점 대상 문항만 골라 앞 3개를 돌려준다. 3개가 안 되거나 모양이 틀리면 ValueError다.
# 예: 학습이 끝난 뒤 생성 종료 점검에 쓸 문항을 학습 전에 미리 골라 둘 때.
def load_check_dev_rows(dev_path: Path) -> list[dict]:
    scored_dev_rows = [
        dev_row for dev_row in read_rows(dev_path) if dev_row.get("scored") is True
    ]
    check_dev_rows = scored_dev_rows[:CHECK_DEV_COUNT]
    if len(check_dev_rows) < CHECK_DEV_COUNT:
        raise ValueError(f"{dev_path}에 채점 대상 문항이 {CHECK_DEV_COUNT}개보다 적다")
    for dev_row in check_dev_rows:
        _check_messages_and_answer(dev_row)
    return check_dev_rows


# 학습 문항 한 줄을 정답(assistant) 토큰에만 loss를 두는 학습 예시로 바꾼다. 길이 한도를 넘으면 자르지 않고 ValueError다.
# 예: 모델을 올린 뒤 train.jsonl 줄마다 부른다.
def to_example(tokenizer, train_row: dict) -> dict:
    prompt_messages = train_row["messages"]
    answer_message = {"role": "assistant", "content": train_row["answer"]}
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full_text = tokenizer.apply_chat_template(
        [*prompt_messages, answer_message],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    input_ids = tokenizer.encode(full_text, add_special_tokens=False)
    _check_answer_span(train_row["id"], prompt_ids, input_ids)
    _check_lengths(train_row["id"], len(prompt_ids), len(input_ids))
    # 정답 뒤의 <|im_end|>와 줄바꿈도 학습 대상이다. 그래야 답을 끝내는 법을 배운다
    labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids) :]
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


# 명령줄 인자를 읽는다. --max-steps는 로컬 점검에서만 받는다.
# 예: main이 맨 처음 부른다.
def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train",
        type=Path,
        required=True,
        help="build_sentence_targets가 만든 train.jsonl",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="드라이브 sft/member2-sentence-r<k> 폴더",
    )
    parser.add_argument("--check-dev", type=Path, help="생성 종료 점검에 쓸 dev.jsonl")
    parser.add_argument(
        "--local-model", help="로컬 점검용 작은 모델. 예: Qwen/Qwen3-0.6B"
    )
    parser.add_argument(
        "--max-steps", type=int, default=-1, help="로컬 점검 전용. -1은 1 epoch"
    )
    arguments = parser.parse_args()
    # Colab에서 공통 학습 값(1 epoch)을 바꾸지 못하게 막는다
    if arguments.max_steps != -1 and arguments.local_model is None:
        parser.error("--max-steps는 --local-model과 함께만 쓴다")
    return arguments


# Trainer에 넘길 학습 값을 돌려준다. Colab은 TRAINING 그대로고, 로컬 점검은 바꾼 값을 덮어쓴다.
# 예: config.json에 적고 Trainer에 넘기기 전에 한 번 만든다.
def _build_training_values(arguments: argparse.Namespace) -> dict:
    if arguments.local_model is None:
        return TRAINING
    return {**TRAINING, **LOCAL_TRAINING, "max_steps": arguments.max_steps}


# config.json에 남길 공통값·방법 고유 값·학습 파일 sha256을 모은다. 로컬 점검이면 바꾼 값도 적는다.
# 예: 처음 실행할 때 쓰고, 이어 할 때 같은 실행인지 비교한다.
def _build_config(
    arguments: argparse.Namespace, train_rows: list[dict], training_values: dict
) -> dict:
    config = {
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "source_revision": _find_git_revision(),
        "train": str(arguments.train),
        "train_sha256": _hash_file(arguments.train),
        "train_examples": len(train_rows),
        "max_input_tokens": MAX_INPUT_TOKENS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "max_seq_length": MAX_SEQ_LENGTH,
        "loss": "assistant tokens only",
        "packing": False,
        "dora": False,
        "lora": LORA,
        "training": TRAINING,
        "method": METHOD,
    }
    if arguments.local_model is not None:
        config["local_overrides"] = {
            "model": arguments.local_model,
            "loader": LOCAL_LOADER,
            "training": {
                key: value
                for key, value in training_values.items()
                if TRAINING.get(key) != value
            },
        }
    return config


# 처음이면 config.json을 쓰고, 이어 하는 중이면 저장된 값과 같은지 본다. 다르면 ValueError다.
# 예: Colab이 끊긴 뒤 다른 train.jsonl로 같은 run-dir를 이어 가려 할 때 막는다.
def _save_or_check_config(run_dir: Path, config: dict) -> None:
    config_path = run_dir / "config.json"
    if not config_path.exists():
        run_dir.mkdir(parents=True, exist_ok=True)
        _write_json(config_path, config)
        return
    if json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError(
            f"{config_path}가 이번 실행과 다르다. 노트북 1절 run_name을 바꿔 새 폴더로 실행한다"
        )


# 학습할 모델과 토크나이저를 올리고 DoRA·rsLoRA가 꺼졌는지 본다. local_model이 없으면 Colab용 14B 4bit다.
# 예: main이 학습 예시를 만들기 전에 부른다.
def _load_model(local_model: str | None):
    if local_model is None:
        model, tokenizer = _load_colab_model()
    else:
        model, tokenizer = _load_local_model(local_model)
    peft_config = model.peft_config["default"]
    if peft_config.use_dora or peft_config.use_rslora:
        raise RuntimeError("DoRA와 rsLoRA는 꺼져 있어야 한다")
    return model, tokenizer


# RFT와 같은 방법으로 14B를 4bit로 올리고 LoRA를 붙인다.
# 예: Colab L4에서 --local-model 없이 실행할 때.
def _load_colab_model():
    # Colab에만 있다. RFT처럼 torch·transformers보다 먼저 불러 unsloth 설정이 먼저 들게 한다
    from unsloth import FastLanguageModel  # noqa: I001  순서를 바꾸면 unsloth 최적화가 빠진다
    import torch
    from transformers import set_seed

    _check_bf16_gpu()
    set_seed(42)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        revision=BASE_REVISION,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        dtype=torch.bfloat16,
    )
    return FastLanguageModel.get_peft_model(model, **LORA), tokenizer


# 작은 모델을 bf16으로 올리고 LORA와 같은 r·alpha·dropout·bias·대상 층으로 LoRA를 붙인다.
# 예: 로컬 GPU에서 Qwen/Qwen3-0.6B로 학습 코드를 끝까지 돌려 볼 때.
def _load_local_model(model_name: str):
    import torch  # 로컬 점검 환경에만 있다
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    _check_bf16_gpu()
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16)
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        r=LORA["r"],
        lora_alpha=LORA["lora_alpha"],
        lora_dropout=LORA["lora_dropout"],
        bias=LORA["bias"],
        target_modules=LORA["target_modules"],
        use_rslora=LORA["use_rslora"],
    )
    return get_peft_model(model, lora_config), tokenizer


# bf16을 쓰는 CUDA GPU가 있는지 본다. 없으면 RuntimeError다.
# 예: 모델을 올리기 직전. Colab에서는 unsloth를 불러온 뒤에 부른다.
def _check_bf16_gpu() -> None:
    import torch  # 학습 환경에만 있다

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("bf16을 쓰는 CUDA GPU(Colab L4)가 필요하다")


# 학습 예시 수와 첫 예시의 정답 토큰을 찍는다. 정답이 잘리지 않고 끝 토큰까지 들었는지 눈으로 본다.
# 예: 학습을 시작하기 직전 한 번.
def _print_first_answer(
    tokenizer, first_question_id: str, examples: list[dict]
) -> None:
    answer_token_ids = [
        token_id for token_id in examples[0]["labels"] if token_id != -100
    ]
    print(
        f"학습 예시 {len(examples)}개 · 첫 예시 {first_question_id}의 정답 토큰:",
        tokenizer.decode(answer_token_ids),
        flush=True,
    )


# 학습 예시로 Trainer를 돌리고 완료 step·지표·로그를 돌려준다. train_loss가 유한하지 않으면 멈춘다.
# 예: 모델을 올리고 학습 예시를 만든 뒤 한 번 부른다.
def _train(model, examples: list[dict], run_dir: Path, training_values: dict) -> dict:
    from transformers import Trainer, TrainingArguments  # 학습 환경에만 있다
    from transformers.trainer_utils import get_last_checkpoint

    checkpoints_dir = run_dir / "checkpoints"
    trainer = Trainer(
        model=model,
        train_dataset=examples,
        args=TrainingArguments(output_dir=str(checkpoints_dir), **training_values),
    )
    last_checkpoint = None
    if checkpoints_dir.is_dir():
        last_checkpoint = get_last_checkpoint(str(checkpoints_dir))
    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)
    train_loss = train_result.metrics["train_loss"]
    if not math.isfinite(train_loss):
        raise RuntimeError(f"train_loss가 유한하지 않다: {train_loss}")
    return {
        "global_step": trainer.state.global_step,
        "metrics": train_result.metrics,
        "log_history": trainer.state.log_history,
    }


# train_log.json을 쓰고 최종 어댑터와 토크나이저를 run-dir/adapter에 저장한다.
# 예: 학습이 끝나자마자, 생성 종료 점검보다 먼저 부른다(점검이 멈춰도 어댑터는 남는다).
def _save_adapter_and_log(model, tokenizer, run_dir: Path, train_log: dict) -> None:
    adapter_dir = run_dir / "adapter"
    _write_json(run_dir / "train_log.json", train_log)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    train_loss = train_log["metrics"]["train_loss"]
    print(
        f"완료 step {train_log['global_step']} · train_loss {train_loss:.4f} · {adapter_dir}",
        flush=True,
    )


# 점검 문항마다 탐욕 디코딩으로 답을 만들어, 어디서 멈췄는지·토큰 수·답을 돌려준다.
# 예: 학습이 끝난 어댑터가 <|im_end|>에서 멈추는지 평가 전에 볼 때.
def _generate_dev_answers(
    model, tokenizer, check_dev_rows: list[dict], is_local: bool
) -> list[dict]:
    if is_local:
        model.eval()
    else:
        from unsloth import FastLanguageModel  # Colab에만 있다

        FastLanguageModel.for_inference(model)
    eos_token_ids = tokenizer.convert_tokens_to_ids(list(EOS_TOKENS))
    return [
        _generate_dev_answer(model, tokenizer, eos_token_ids, dev_row)
        for dev_row in check_dev_rows
    ]


# dev 문항 하나를 평가와 같은 설정(탐욕, 출력 512, thinking 꺼짐)으로 답하게 한다.
# 예: _generate_dev_answers가 점검 문항마다 부른다.
def _generate_dev_answer(
    model, tokenizer, eos_token_ids: list[int], dev_row: dict
) -> dict:
    import torch  # 학습 환경에만 있다

    prompt_ids = tokenizer.apply_chat_template(
        dev_row["messages"],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    input_ids = torch.tensor([prompt_ids], device=model.device)
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            do_sample=False,
            # generation_config의 샘플링 기본값을 끈다(평가와 같다)
            temperature=None,
            top_p=None,
            top_k=None,
            max_new_tokens=MAX_NEW_TOKENS,
            eos_token_id=eos_token_ids,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_token_ids = output_ids[0, input_ids.shape[-1] :].tolist()
    return {
        "id": dev_row["id"],
        "output_tokens": len(new_token_ids),
        "stop_reason": _find_stop_reason(tokenizer, new_token_ids),
        "answer": tokenizer.decode(new_token_ids, skip_special_tokens=True).strip(),
    }


# 답이 eos로 끝났으면 그 토큰 글자를, 출력 한도에서 잘렸으면 "max_new_tokens"를 돌려준다.
# 예: <|im_end|>로 멈췄는지 train_log.json에 남길 때.
def _find_stop_reason(tokenizer, new_token_ids: list[int]) -> str:
    last_token = tokenizer.convert_ids_to_tokens(new_token_ids[-1])
    if last_token in EOS_TOKENS:
        return last_token
    return "max_new_tokens"


# 생성 종료 점검 결과를 한 줄씩 찍고, 출력 한도에서 잘린 답이 있으면 눈에 띄는 경고를 찍는다.
# 예: 학습이 끝나고 점검 답을 만든 직후. 잘려도 학습은 성공으로 둔다.
def _print_generation_end_check(dev_answers: list[dict]) -> None:
    for number, dev_answer in enumerate(dev_answers, 1):
        print(
            f"생성 종료 점검 {number}/{len(dev_answers)} {dev_answer['id']} · "
            f"{dev_answer['output_tokens']}토큰 · {dev_answer['stop_reason']} · "
            f"{dev_answer['answer'][:200]}",
            flush=True,
        )
    capped_count = sum(
        dev_answer["stop_reason"] == "max_new_tokens" for dev_answer in dev_answers
    )
    if capped_count == 0:
        print(
            f"생성 종료 점검 통과: {len(dev_answers)}문항 모두 eos로 끝났다", flush=True
        )
        return
    banner = "!" * 72
    print(
        f"{banner}\n경고: 생성 종료 점검 {capped_count}/{len(dev_answers)}문항이 "
        f"{MAX_NEW_TOKENS}토큰에서 잘렸다. 답을 끝내는 토큰을 배우지 못했을 수 있다.\n"
        f"평가 노트북을 돌리기 전에 train_log.json의 generation_check를 본다.\n{banner}",
        flush=True,
    )


# 문항 id가 겹치지 않고 모두 공용 1,658문항 안에 있는지 본다. 아니면 ValueError다.
# 예: dev 문항이 학습 파일에 섞였거나 같은 문항이 두 번 들어갔을 때.
def _check_question_ids(train_rows: list[dict]) -> None:
    id_counts = Counter(train_row["id"] for train_row in train_rows)
    repeated_ids = sorted(
        question_id for question_id, count in id_counts.items() if count > 1
    )
    if repeated_ids:
        raise ValueError(f"train.jsonl에 두 번 이상 나온 id가 있다: {repeated_ids[:3]}")
    shared_ids = {id_record["id"] for id_record in read_rows(SHARED_SFT_IDS)}
    outside_ids = sorted(set(id_counts) - shared_ids)
    if outside_ids:
        raise ValueError(f"공용 1,658문항 밖의 id가 있다: {outside_ids[:3]}")


# 학습 문항 한 줄이 채점 대상이고 system·user messages와 빈 곳 없는 answer를 갖췄는지 본다.
# 예: load_train이 줄마다 부른다.
def _check_train_row(train_row: dict) -> None:
    if train_row.get("scored") is not True:
        raise ValueError(
            f"{train_row['id']}: 채점 대상(scored true)이 아니다. 전항록·철민 문항은 뺀다"
        )
    _check_messages_and_answer(train_row)


# messages가 system·user 두 개뿐이고 answer가 비지 않았는지 본다. 아니면 ValueError다.
# 예: assistant 답이 messages에 섞여 정답이 두 번 들어갈 때.
def _check_messages_and_answer(question_row: dict) -> None:
    roles = [message.get("role") for message in question_row.get("messages", [])]
    if roles != ["system", "user"]:
        raise ValueError(
            f"{question_row['id']}: messages는 system·user 두 개여야 한다(지금 {roles})"
        )
    answer = question_row.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"{question_row['id']}: answer가 비었다")


# 입력 토큰이 전체 토큰의 앞부분이고 그 뒤에 정답 토큰이 있는지 본다. 아니면 ValueError다.
# 예: 채팅 템플릿이 정답 앞의 생각 칸(<think>)을 입력과 다르게 그려 정답 위치가 어긋날 때.
def _check_answer_span(
    question_id: str, prompt_ids: list[int], input_ids: list[int]
) -> None:
    if input_ids[: len(prompt_ids)] != prompt_ids or len(input_ids) == len(prompt_ids):
        raise ValueError(f"{question_id}: 정답 위치를 찾지 못했다. 채팅 템플릿을 본다")


# 입력·정답(끝 토큰 포함)·전체 토큰 수가 공통 한도 안인지 본다. 넘으면 자르지 않고 ValueError다.
# 예: 정답 문장이 너무 길거나 지문이 3,584토큰을 넘는 문항이 들어왔을 때.
def _check_lengths(
    question_id: str, prompt_token_count: int, total_token_count: int
) -> None:
    answer_token_count = total_token_count - prompt_token_count
    if (
        prompt_token_count > MAX_INPUT_TOKENS
        or answer_token_count > MAX_NEW_TOKENS
        or total_token_count > MAX_SEQ_LENGTH
    ):
        raise ValueError(
            f"{question_id}: 입력 {prompt_token_count}·정답 {answer_token_count}토큰이 "
            f"한도(입력 {MAX_INPUT_TOKENS}·정답 {MAX_NEW_TOKENS})를 넘는다. "
            "train.jsonl을 다시 만든다"
        )


# 파일의 sha256을 돌려준다.
# 예: config.json에 학습 파일 sha256을 남길 때.
def _hash_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# 지금 코드의 git 커밋 SHA를 돌려준다. git이 없으면 None이다.
# 예: config.json에 어떤 코드로 학습했는지 남길 때.
def _find_git_revision() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# 사람이 읽기 좋게 들여 쓴 UTF-8 JSON 파일을 쓴다.
# 예: config.json과 train_log.json을 쓸 때.
def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
