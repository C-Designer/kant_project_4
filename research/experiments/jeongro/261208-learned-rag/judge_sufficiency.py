"""주지표 '의미상 근거 충분 O/X'를 LLM 판정기(공통 초안 gpt-4.1-mini)로 매긴다. 실행기 결과 파일의 packed 칸을 읽는다.
판정기에는 질문·기준 정답·실제 입력 근거만 주고 실행 이름·지정 지문 ID는 숨긴다. 같은 입력의 판정은 캐시로 다시 쓴다."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import httpx

from scripts.freeze_splits import read_rows

from .env_key import load_api_key

PROMPT_VERSION = "sufficiency-v1"  # 팀 공통 판정문이 정해지면 그 글과 버전으로 바꾼다
DEFAULT_MODEL = "gpt-4.1-mini-2025-04-14"
# 공통 초안 모델을 못 쓰는 프로젝트면 차례로 다음 모델을 쓴다(쓴 모델은 판정 줄의 judged_by와 요약에 남는다)
DEFAULT_MODELS = [DEFAULT_MODEL, "gpt-4.1-mini", "gpt-6-luna"]
REASONING_MODEL_PREFIXES = ("gpt-5", "gpt-6", "o1", "o3", "o4")
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
RETRYABLE_STATUS_CODES = (429, 500, 502, 503, 504)
MAX_RETRY_SECONDS = 300
SYSTEM_MESSAGE = (
    "너는 검색 근거 판정자다. 질문과 기준 정답, 모델 입력에 실제로 들어간 근거 조각을 보고 "
    "그 조각만으로 기준 정답을 뒷받침할 수 있는지 판정한다."
)
USER_TEMPLATE = """[질문]
{question}

[기준 정답]
{reference}

[입력 근거]
{evidence}

판정 규칙
- 기준 정답에 필요한 근거가 하나 이상의 조각에 명시되거나 명확히 연결되면 O다.
- 주제만 같거나, 다른 기관·시점·조건의 근거이면 X다.
- 핵심 내용이 잘려서 조각에 없으면 X다.
- 조각 밖의 지식으로 보충하지 않는다.
JSON 하나로만 답한다."""
# 판정기 출력 모양. 구조화 출력으로 이 모양만 받는다
VERDICT_SCHEMA = {
    "name": "sufficiency_verdict",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["O", "X"]},
            "evidence_ids": {"type": "array", "items": {"type": "string"}},
            "quote": {"type": "string"},
            "missing": {"type": "string"},
            "reason": {"type": "string"},
        },
        "required": ["verdict", "evidence_ids", "quote", "missing", "reason"],
        "additionalProperties": False,
    },
}


# 판정 호출이 끝내 실패했다. 실패한 문항은 판정 파일에 쓰지 않고 다음 실행에서 다시 판정한다.
# 예: 키가 틀렸거나 5분 동안 429가 계속될 때.
class JudgeError(RuntimeError):
    pass


# 판정 하나. verdict는 O 또는 X다.
# 예: 판정 파일 한 줄의 핵심 칸.
@dataclass(frozen=True)
class Verdict:
    verdict: str
    evidence_ids: list[str]
    quote: str
    missing: str
    reason: str


# OpenAI 채팅 API로 판정을 받는 판정기. temperature 0, 구조화 출력.
# 예: OpenAIJudge(DEFAULT_MODEL).judge(messages)
class OpenAIJudge:
    # 키는 환경변수 OPENAI_API_KEY에서만 읽는다(코드·로그에 남기지 않는다).
    # 예: 판정 실행에서 한 번 만든다.
    def __init__(self, model: str, client: httpx.Client | None = None):
        self.model = model
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise JudgeError("OPENAI_API_KEY가 없다(.env나 Colab 보안 비밀에 넣는다)")
        self.client = client or httpx.Client(timeout=120)

    # 메시지를 보내 판정을 받는다. 일시 오류는 5분까지 기다렸다 다시 보낸다.
    # 예: judge_question이 캐시에 없는 문항마다 부른다.
    def judge(self, messages: list[dict]) -> Verdict:
        deadline_at = time.monotonic() + MAX_RETRY_SECONDS
        wait_seconds = 2.0
        while True:
            response = self._post_or_none(messages)
            if (
                response is not None
                and response.status_code not in RETRYABLE_STATUS_CODES
            ):
                return _to_verdict(response)
            if time.monotonic() + wait_seconds > deadline_at:
                raise JudgeError(f"{MAX_RETRY_SECONDS}초 동안 판정을 못 받았다")
            time.sleep(wait_seconds)
            wait_seconds = min(wait_seconds * 2, 30.0)

    # 요청 한 번을 보낸다. 연결이 끊기면 None(다시 시도할 대상).
    # 예: judge가 반복마다 부른다.
    def _post_or_none(self, messages: list[dict]) -> httpx.Response | None:
        payload = {
            "model": self.model,
            "messages": messages,
            "response_format": {"type": "json_schema", "json_schema": VERDICT_SCHEMA},
            **_sampling_values(self.model),
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            return self.client.post(OPENAI_CHAT_URL, headers=headers, json=payload)
        except httpx.TransportError:
            return None


# 결과 줄 하나의 판정 메시지를 만든다. 실행 이름·지정 지문 ID·생성 답은 넣지 않는다.
# 예: build_judge_messages(result_row)
def build_judge_messages(result_row: dict) -> list[dict]:
    evidence_blocks = [
        f"[{packed['evidence_id']}] {packed['title']}\n{packed['text']}"
        for packed in result_row["packed"]
    ]
    user_message = USER_TEMPLATE.format(
        question=result_row["question"],
        reference=result_row["reference"],
        evidence="\n\n".join(evidence_blocks),
    )
    return [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": user_message},
    ]


# 판정 입력이 같으면 같은 값이 나오는 캐시 키를 만든다(판정문 버전·모델·메시지).
# 예: 두 실행이 같은 문항에 같은 근거 5개를 넣었으면 판정을 한 번만 받는다.
def build_cache_key(model: str, messages: list[dict]) -> str:
    payload = json.dumps(
        [PROMPT_VERSION, model, messages], ensure_ascii=False, sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# 결과 줄 하나를 판정한다. 근거가 비었으면 호출 없이 X, 캐시에 있으면 캐시 값을 쓴다.
# 예: judge_rows가 문항마다 부른다.
def judge_question(result_row: dict, judge, cache: dict[str, dict]) -> dict:
    if result_row.get("error") or not result_row.get("packed"):
        return _to_judgment_row(result_row, _empty_evidence_verdict(), "규칙", None)
    messages = build_judge_messages(result_row)
    cache_key = build_cache_key(judge.model, messages)
    if cache_key in cache:
        return _to_judgment_row(
            result_row, Verdict(**cache[cache_key]), "캐시", cache_key
        )
    verdict = judge.judge(messages)
    cache[cache_key] = verdict.__dict__
    return _to_judgment_row(result_row, verdict, judge.model, cache_key)


# 판정 결과를 세어 요약한다. 지정 지문 밖 근거 충분·지정 지문 포함 근거 부족도 따로 센다(팀 계획).
# 예: 실행·문항 묶음마다 요약표 한 줄.
def summarize_judgments(judgment_rows: list[dict]) -> dict:
    return {
        "questions": len(judgment_rows),
        "sufficient": sum(row["verdict"] == "O" for row in judgment_rows),
        "sufficient_outside_gold": sum(
            row["verdict"] == "O" and not row["packed_context_id_hit"]
            for row in judgment_rows
        ),
        "insufficient_with_gold": sum(
            row["verdict"] == "X" and row["packed_context_id_hit"]
            for row in judgment_rows
        ),
        "api_calls": sum(
            row["judged_by"] not in ("캐시", "규칙") for row in judgment_rows
        ),
    }


# 실행 하나의 문항 묶음을 판정해 <실행>/<묶음>.judge.jsonl에 쓴다. 끝난 문항은 건너뛴다.
# 예: main이 실행·묶음마다 부른다.
def judge_rows(
    result_rows: list[dict],
    judge,
    cache: dict[str, dict],
    judgment_path: Path,
    cache_path: Path,
    workers: int = 1,
) -> list[dict]:
    done_rows = {row["id"]: row for row in _read_rows_if_exists(judgment_path)}
    pending_rows = [row for row in result_rows if row["id"] not in done_rows]
    with (
        open(judgment_path, "a", encoding="utf-8", newline="\n") as stream,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        # 판정은 여러 스레드로 받고, 파일 쓰기는 이 스레드에서 원래 순서대로 한다
        for judgment_row in pool.map(
            lambda row: judge_question(row, judge, cache), pending_rows
        ):
            stream.write(json.dumps(judgment_row, ensure_ascii=False) + "\n")
            stream.flush()
            _append_cache(cache_path, judgment_row, cache)
            done_rows[judgment_row["id"]] = judgment_row
    return [done_rows[row["id"]] for row in result_rows]


# 판정할 실행을 차례로 판정하고 요약을 찍는다.
# 예: python -m research.experiments.jeongro.261208-learned-rag.judge_sufficiency --runs-dir <폴더>
#     --runs bm25 hybrid_rerank tuned_hybrid --sets dev   (호출 전에 --dry-run으로 호출 수부터 본다)
def main() -> None:
    arguments = _parse_arguments()
    cache_path = arguments.runs_dir / "judge-cache.jsonl"
    cache = _load_cache(cache_path)
    if arguments.dry_run:
        print(json.dumps(_count_calls(arguments, cache), ensure_ascii=False, indent=2))
        return
    env_path = load_api_key(arguments.env_file)
    print(f"키: {env_path or '환경변수'}에서 읽음(값은 출력하지 않음)", flush=True)
    model = choose_available_model(arguments.model)
    print(f"판정 모델: {model}", flush=True)
    judge = OpenAIJudge(model)
    summary = {}
    for run_name in arguments.runs:
        for set_name in arguments.sets:
            result_rows = read_rows(arguments.runs_dir / run_name / f"{set_name}.jsonl")
            judgment_path = arguments.runs_dir / run_name / f"{set_name}.judge.jsonl"
            rows = judge_rows(
                result_rows, judge, cache, judgment_path, cache_path, arguments.workers
            )
            summary[f"{run_name}/{set_name}"] = summarize_judgments(rows)
            print(
                run_name,
                set_name,
                json.dumps(summary[f"{run_name}/{set_name}"], ensure_ascii=False),
            )
    summary["judge_model"] = model
    summary["prompt_version"] = PROMPT_VERSION
    (arguments.runs_dir / "judge-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# 명령줄 인자를 읽는다.
# 예: main이 처음에 부른다.
def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument(
        "--sets", nargs="+", default=["dev"], choices=["dev", "holdout", "final"]
    )
    parser.add_argument(
        "--model", nargs="+", default=DEFAULT_MODELS, help="쓸 수 있는 첫 모델을 쓴다"
    )
    parser.add_argument(
        "--workers", type=int, default=8, help="동시에 보낼 판정 요청 수"
    )
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument(
        "--dry-run", action="store_true", help="호출 없이 필요한 호출 수만 센다"
    )
    return parser.parse_args()


# 호출 없이, 캐시와 실행 사이 중복을 뺀 실제 호출 수를 센다.
# 예: 비용이 드는 실행 전에 무료로 확인할 때.
def _count_calls(arguments: argparse.Namespace, cache: dict[str, dict]) -> dict:
    keys_to_call, empty_count, total_count = set(), 0, 0
    for run_name in arguments.runs:
        for set_name in arguments.sets:
            for result_row in read_rows(
                arguments.runs_dir / run_name / f"{set_name}.jsonl"
            ):
                total_count += 1
                if result_row.get("error") or not result_row.get("packed"):
                    empty_count += 1
                    continue
                cache_key = build_cache_key(
                    arguments.model[0], build_judge_messages(result_row)
                )
                if cache_key not in cache:
                    keys_to_call.add(cache_key)
    return {
        "result_rows": total_count,
        "empty_evidence": empty_count,
        "api_calls_needed": len(keys_to_call),
    }


# 후보 모델을 차례로 짧게 불러, 이 프로젝트에서 쓸 수 있는 첫 모델을 고른다(권한 없음·없는 모델이면 다음).
# 예: gpt-4.1-mini 권한이 없으면 gpt-6-luna를 고른다.
def choose_available_model(
    models: list[str], client: httpx.Client | None = None
) -> str:
    client = client or httpx.Client(timeout=60)
    headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
    for model in models:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "OK라고만 답해"}],
            **_sampling_values(model),
        }
        response = client.post(OPENAI_CHAT_URL, headers=headers, json=payload)
        if response.status_code == 200:
            return model
        if response.status_code not in (403, 404):
            raise JudgeError(
                f"{model}: HTTP {response.status_code}: {response.text[:300]}"
            )
        print(
            f"{model}: 이 프로젝트에서 못 씀(HTTP {response.status_code}) → 다음 모델",
            flush=True,
        )
    raise JudgeError("쓸 수 있는 판정 모델이 없다")


# 모델 종류에 맞는 생성 값. 일반 모델은 temperature 0, 추론 모델은 temperature 대신 추론 강도 low.
# 예: gpt-4.1-mini → {"temperature": 0.0}, gpt-6-luna → {"reasoning_effort": "low"}
def _sampling_values(model: str) -> dict:
    if model.startswith(REASONING_MODEL_PREFIXES):
        return {"reasoning_effort": "low", "max_completion_tokens": 4000}
    return {"temperature": 0.0}


# 모델 응답을 Verdict로 바꾼다. 고칠 수 없는 오류나 모양이 다른 답은 JudgeError.
# 예: OpenAIJudge.judge가 성공 응답을 받았을 때.
def _to_verdict(response: httpx.Response) -> Verdict:
    if response.status_code >= 400:
        raise JudgeError(f"HTTP {response.status_code}: {response.text[:300]}")
    try:
        content = response.json()["choices"][0]["message"]["content"]
        return Verdict(**json.loads(content))
    except (KeyError, IndexError, ValueError, TypeError) as error:
        raise JudgeError(f"판정 응답 모양이 다르다: {response.text[:300]}") from error


# 근거가 비었을 때의 판정. 팀 계획대로 빈 검색은 X다.
# 예: 검색 오류로 입력 근거가 없는 문항.
def _empty_evidence_verdict() -> Verdict:
    return Verdict("X", [], "", "입력 근거 없음", "빈 검색은 X(공통 규칙)")


# 판정 파일 한 줄을 만든다. 지정 지문 입력 여부는 집계용으로만 남긴다(판정기에는 안 보냈다).
# 예: judge_question이 부른다.
def _to_judgment_row(
    result_row: dict, verdict: Verdict, judged_by: str, cache_key: str | None
) -> dict:
    return {
        "id": result_row["id"],
        "run": result_row.get("run"),
        "set": result_row.get("set"),
        **verdict.__dict__,
        "packed_context_id_hit": bool(result_row.get("packed_context_id_hit")),
        "judged_by": judged_by,
        "prompt_version": PROMPT_VERSION,
        "cache_key": cache_key,
    }


# 판정 캐시 파일(키 → 판정)을 읽는다.
# 예: main이 처음에 부른다.
def _load_cache(cache_path: Path) -> dict[str, dict]:
    cache = {}
    for row in _read_rows_if_exists(cache_path):
        cache[row["cache_key"]] = row["verdict"]
    return cache


# 새로 받은 판정을 캐시 파일 끝에 붙인다. 캐시에서 온 판정이나 규칙 판정은 붙이지 않는다.
# 예: judge_rows가 문항마다 부른다.
def _append_cache(cache_path: Path, judgment_row: dict, cache: dict[str, dict]) -> None:
    if judgment_row["judged_by"] in ("캐시", "규칙"):
        return
    entry = {
        "cache_key": judgment_row["cache_key"],
        "verdict": cache[judgment_row["cache_key"]],
    }
    with open(cache_path, "a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")


# 파일이 있으면 줄마다 JSON을 읽고, 없으면 빈 목록이다.
# 예: 끊긴 판정을 이어 갈 때.
def _read_rows_if_exists(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


if __name__ == "__main__":
    main()
