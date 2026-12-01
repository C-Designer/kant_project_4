"""정제 시험 요청을 Endpoint에 하나씩 보내 답을 모은다. 끊겨도 다시 돌리면 받은 답은 건너뛴다.

주소·모델명·토큰은 .env의 HF_ENDPOINT_URL(/v1까지)·SERVICE_MODEL·HF_TOKEN을 쓴다.

실행 (저장소 루트, PowerShell):
  $env:PYTHONPATH = "."
  uv run --group dev python experiments/jeongro/261130-preprocessing-comparison/ask_trials.py --questions data/splits/dev.jsonl
로컬 1.7B로 먼저 돌려 보기: 위 명령 뒤에 --endpoint-url http://127.0.0.1:8001/v1 --model qwen3-1.7b-base
"""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import httpx
import yaml
from dotenv import load_dotenv

from trial_data import (
    ANSWERS_FILE,
    REQUESTS_FILE,
    build_output_dir,
    check_question_set_is_not_final,
    load_latest_answers,
    read_jsonl,
)

GENERATION_PATH = Path("config/generation.yaml")
TIMEOUT_SECONDS = 180  # 14B가 256토큰을 끝까지 쓰는 답도 기다린다


class Endpoint(NamedTuple):
    """OpenAI 호환 Endpoint 하나. token은 출력·파일에 남기지 않는다."""

    url: str
    model: str
    token: str


def ask_trials(output_dir: Path, endpoint: Endpoint, generation: dict) -> Counter:
    """답이 없는 요청만 하나씩 보내 답 파일에 덧붙이고, 상태별 개수를 돌려준다.

    예: ask_trials(TRIALS_DIR / "dev", endpoint, generation) → Counter({"ok": 58})
    """
    requests = read_jsonl(output_dir / REQUESTS_FILE)
    answers_path = output_dir / ANSWERS_FILE
    pending_requests = find_pending_requests(
        requests, load_latest_answers(answers_path)
    )
    statuses = Counter()
    # 한 번에 하나씩 보낸다. 묶어 보내면 온도 0이어도 답이 갈라질 수 있다 (개인 실험에서 확인)
    with httpx.Client(timeout=TIMEOUT_SECONDS) as client:
        for number, request in enumerate(pending_requests, start=1):
            answer = ask_endpoint(client, endpoint, generation, request)
            _append_jsonl(
                answers_path, answer
            )  # 받을 때마다 써서 끊겨도 받은 답은 남는다
            statuses[answer["status"]] += 1
            _print_progress(number, len(pending_requests), answer)
    return statuses


def find_pending_requests(
    requests: list[dict], answers_by_id: dict[str, dict]
) -> list[dict]:
    """성공한 답이 없는 요청만 고른다. 실패했던 요청은 다시 보낸다.

    예: find_pending_requests([{"request_id": "a"}], {"a": {"status": "ok"}}) → []
    """
    return [
        request
        for request in requests
        if answers_by_id.get(request["request_id"], {}).get("status") != "ok"
    ]


def ask_endpoint(
    client: httpx.Client, endpoint: Endpoint, generation: dict, request: dict
) -> dict:
    """요청 하나를 보내 답 기록을 돌려준다. 호출이 실패해도 멈추지 않고 실패 기록을 돌려준다.

    예: ask_endpoint(client, endpoint, generation, request)["status"] → "ok"
    """
    started_at = time.perf_counter()
    try:
        response = client.post(
            endpoint.url.rstrip("/") + "/chat/completions",
            json=build_chat_payload(endpoint.model, generation, request),
            headers=_build_headers(endpoint.token),
        )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        answer_text = choice["message"]["content"]
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as error:
        return _build_failed_answer(request, endpoint.model, error)
    return {
        "request_id": request["request_id"],
        "model": endpoint.model,
        "status": "ok",
        "answer": answer_text,
        "finish_reason": choice.get("finish_reason"),
        "latency_ms": round((time.perf_counter() - started_at) * 1000),
    }


def build_chat_payload(model: str, generation: dict, request: dict) -> dict:
    """공용 생성 설정 그대로 채팅 요청 본문을 만든다. 두 지문의 요청은 지문만 다르다.

    예: build_chat_payload("qwen3-14b-base", generation, request)["temperature"] → 0.0
    """
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": request["system"]},
            {"role": "user", "content": request["user"]},
        ],
        "temperature": generation["temperature"],
        "top_p": generation["top_p"],
        "max_tokens": generation["max_new_tokens"],
        "seed": generation["seed"],
    }


def load_endpoint(endpoint_url: str | None, model: str | None) -> Endpoint:
    """명령 옵션이 없으면 .env 값으로 Endpoint를 정한다. 주소나 모델명이 비면 멈춘다.

    예: load_endpoint("http://127.0.0.1:8001/v1", "qwen3-1.7b-base").model → "qwen3-1.7b-base"
    """
    load_dotenv()
    endpoint = Endpoint(
        url=endpoint_url or os.getenv("HF_ENDPOINT_URL", ""),
        model=model or os.getenv("SERVICE_MODEL", ""),
        token=os.getenv("HF_TOKEN", ""),
    )
    if not endpoint.url or not endpoint.model:
        raise SystemExit(
            ".env의 HF_ENDPOINT_URL·SERVICE_MODEL을 채우거나 옵션으로 준다."
        )
    return endpoint


def main() -> None:
    options = _parse_command_options()
    check_question_set_is_not_final(options.questions)
    endpoint = load_endpoint(options.endpoint_url, options.model)
    generation = yaml.safe_load(GENERATION_PATH.read_text(encoding="utf-8"))
    statuses = ask_trials(build_output_dir(options.questions), endpoint, generation)
    print(f"끝: {dict(statuses) or '보낼 요청 없음'} (모델 {endpoint.model})")


def _build_headers(token: str) -> dict[str, str]:
    if not token:
        return {}
    return {"Authorization": f"Bearer {token}"}


def _build_failed_answer(request: dict, model: str, error: Exception) -> dict:
    return {
        "request_id": request["request_id"],
        "model": model,
        "status": "failed",
        "error": _describe_error(error),
    }


def _describe_error(error: Exception) -> str:
    # 응답 본문은 남기지 않는다. 서버가 요청 내용을 되돌려 줄 수 있다
    if isinstance(error, httpx.HTTPStatusError):
        return f"HTTP {error.response.status_code}"
    return type(error).__name__


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def _print_progress(number: int, total: int, answer: dict) -> None:
    preview = (answer.get("answer") or answer.get("error", ""))[:60]
    latency = f"{answer['latency_ms']}ms" if "latency_ms" in answer else ""
    print(
        f"[{number}/{total}] {answer['request_id']} {answer['status']} {latency} {preview!r}"
    )


def _parse_command_options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--endpoint-url", help="예: http://127.0.0.1:8001/v1")
    parser.add_argument("--model", help="예: qwen3-14b-base")
    return parser.parse_args()


if __name__ == "__main__":
    main()
