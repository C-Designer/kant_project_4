"""검색 결과를 GPT-6 Luna가 한 번 검수한다(폴백 1회). 위 5개 조각마다 질문의 답이 들어 있는지 판별하고,
답이 없다고 본 조각이 있으면 다음 후보 5개를 한 번 더 가져와 판별한 뒤, 답이 있다고 본 조각을 위로 올린다.
모델 없이 기존 실행 결과 파일(상위 20 후보)을 읽어 돌린다. Luna에는 질문과 지문만 주고 기준 정답·지정 지문은 주지 않는다."""

import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import httpx
import numpy as np

from research.evaluation import community_inputs
from research.evaluation.run_dev import Inputs

from .env_key import load_api_key
from .rag_data import (
    Chunk,
    SearchCorpus,
    build_search_corpus,
    load_corpus,
    unseal_final,
)
from .retrievers import ScoredChunk
from .run_rag import (
    EvaluationTarget,
    SearchResources,
    build_result_row,
    load_targets,
    summarize_rows,
)
from .service_packing import ServicePacker
from .settings import RunSpec, list_run_specs, load_settings

PROMPT_VERSION = "luna-check-v1"
DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_EFFORT = "low"
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
RETRYABLE_STATUS_CODES = (429, 500, 502, 503, 504)
MAX_RETRY_SECONDS = 300
MAX_COMPLETION_TOKENS = 4000
PRICE_PER_MILLION_TOKENS = {
    "input": 0.10,
    "output": 0.50,
}  # GPT-6 Luna 표준 요금(2026-12 모델 문서)
NEIGHBOR_WIDTH = 1  # Luna가 읽는 지문과 '앞뒤 붙이기' 입력 모두 조각 앞뒤 1조각씩
SYSTEM_MESSAGE = (
    "너는 검색 결과 검수자다. 질문과 검색된 지문들을 보고, "
    "각 지문에 질문이 묻는 답이 직접 들어 있는지 판정한다."
)
USER_TEMPLATE = """[질문]
{question}

[지문]
{passages}

판정 규칙
- 지문만 읽고 질문에 답할 수 있으면(답의 핵심 내용이 지문에 적혀 있으면) true다.
- 주제나 낱말만 비슷하고 질문이 묻는 답이 없으면 false다.
- 지문 밖의 지식으로 보충하지 않는다.
{ids} 모두에 대해 JSON 하나로만 답한다."""
# Luna 출력 모양. 구조화 출력으로 이 모양만 받는다
CHECK_SCHEMA = {
    "name": "passage_check",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "passages": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "has_answer": {"type": "boolean"},
                    },
                    "required": ["id", "has_answer"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["passages"],
        "additionalProperties": False,
    },
}


# Luna 호출이 끝내 실패했다. 키·모델 이름 오류(4xx)는 바로, 일시 오류는 5분 뒤에 멈춘다.
# 예: 키가 틀려 401이 올 때.
class LunaError(RuntimeError):
    pass


# Luna 판별 한 번의 결과. labels는 지문 번호(P1…)마다 답이 있는지다.
# 예: check_question이 1차·2차 판별 결과로 받는다.
@dataclass(frozen=True)
class LunaCall:
    labels: dict[str, bool]
    latency_ms: float
    input_tokens: int
    output_tokens: int
    source: str  # "api" 또는 "cache"


# OpenAI 채팅 API로 지문 판별을 받는다. 같은 입력은 캐시 파일에서 다시 쓴다(다시 돌려도 돈이 안 든다).
# 예: LunaChecker("gpt-6-luna", "low", runs_dir / "luna-cache.jsonl").check(messages)
class LunaChecker:
    # 키는 환경변수 OPENAI_API_KEY에서만 읽는다(코드·로그에 남기지 않는다).
    # 예: main에서 한 번 만들어 문항 스레드가 같이 쓴다.
    def __init__(
        self,
        model: str,
        effort: str,
        cache_path: Path,
        client: httpx.Client | None = None,
    ):
        self.model = model
        self.effort = effort
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise LunaError("OPENAI_API_KEY가 없다(.env에 넣는다)")
        self.client = client or httpx.Client(timeout=120)
        self.cache_path = cache_path
        self.cache = _read_cache(cache_path)
        self.lock = threading.Lock()

    # 메시지 하나를 판별한다. 캐시에 있으면 호출하지 않는다.
    # 예: check_question이 1차·2차 판별마다 부른다.
    def check(self, messages: list[dict]) -> LunaCall:
        cache_key = build_cache_key(self.model, self.effort, messages)
        with self.lock:
            cached = self.cache.get(cache_key)
        if cached is not None:
            return LunaCall(cached["labels"], 0.0, 0, 0, "cache")
        started_at = time.perf_counter()
        body = self._post_with_retry(messages)
        latency_ms = (time.perf_counter() - started_at) * 1000
        labels = _parse_labels(body)
        usage = body.get("usage") or {}
        call = LunaCall(
            labels,
            latency_ms,
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
            "api",
        )
        self._save(cache_key, call)
        return call

    # 요청을 보내고, 일시 오류는 5분까지 기다렸다 다시 보낸다. 그 밖의 오류는 바로 멈춘다.
    # 예: check가 캐시에 없는 입력마다 부른다.
    def _post_with_retry(self, messages: list[dict]) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "reasoning_effort": self.effort,
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
            "response_format": {"type": "json_schema", "json_schema": CHECK_SCHEMA},
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        deadline_at = time.monotonic() + MAX_RETRY_SECONDS
        wait_seconds = 2.0
        while True:
            try:
                response = self.client.post(
                    OPENAI_CHAT_URL, headers=headers, json=payload
                )
            except httpx.TransportError:
                response = None
            if response is not None and response.status_code == 200:
                return response.json()
            if (
                response is not None
                and response.status_code not in RETRYABLE_STATUS_CODES
            ):
                raise LunaError(
                    f"HTTP {response.status_code}: {_error_message(response)}"
                )
            if time.monotonic() + wait_seconds > deadline_at:
                raise LunaError(f"{MAX_RETRY_SECONDS}초 동안 판별을 못 받았다")
            time.sleep(wait_seconds)
            wait_seconds = min(wait_seconds * 2, 30.0)

    # 판별 결과를 캐시와 캐시 파일에 남긴다(문항 스레드가 같이 쓰므로 잠근다).
    # 예: check가 API 호출 뒤에 부른다.
    def _save(self, cache_key: str, call: LunaCall) -> None:
        with self.lock:
            self.cache[cache_key] = {"labels": call.labels}
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "a", encoding="utf-8", newline="\n") as stream:
                row = {"key": cache_key, "labels": call.labels}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")


# 조각 하나를 Luna가 읽을 글로 만든다. 같은 지문 안에서 앞뒤 width조각을 이어 붙인다.
# 예: 답이 조각 경계에 걸려도 Luna가 답이 있는 지문으로 보게 한다.
def build_view_text(chunk: Chunk, search_corpus: SearchCorpus, width: int) -> str:
    context_chunks = search_corpus.chunks_by_context[chunk.context_id]
    position = next(
        i for i, c in enumerate(context_chunks) if c.chunk_id == chunk.chunk_id
    )
    first = max(0, position - width)
    last = min(len(context_chunks) - 1, position + width)
    return "".join(c.text for c in context_chunks[first : last + 1])


# 판별 메시지를 만든다. 질문과 지문만 넣는다(기준 정답·지정 지문 ID·실행 이름은 넣지 않는다).
# 예: build_check_messages("국회 생산성…", 위_5_조각, search_corpus)
def build_check_messages(
    question: str, chunks: list[Chunk], search_corpus: SearchCorpus
) -> list[dict]:
    blocks = [
        f"[P{number}] {chunk.title}\n{build_view_text(chunk, search_corpus, NEIGHBOR_WIDTH)}"
        for number, chunk in enumerate(chunks, start=1)
    ]
    ids = ", ".join(f"P{number}" for number in range(1, len(chunks) + 1))
    user_message = USER_TEMPLATE.format(
        question=question, passages="\n\n".join(blocks), ids=ids
    )
    return [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": user_message},
    ]


# 판별 입력이 같으면 같은 값이 나오는 캐시 키(판별문 버전·모델·추론 강도·메시지).
# 예: 같은 문항을 다시 돌리면 호출 없이 캐시를 쓴다.
def build_cache_key(model: str, effort: str, messages: list[dict]) -> str:
    payload = json.dumps(
        [PROMPT_VERSION, model, effort, messages], ensure_ascii=False, sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# 판별 결과로 새 순서를 만든다. 답이 있다고 본 조각(1차→2차, 원래 순위 순)을 앞에,
# 답이 없다고 본 조각을 그 뒤에, 판별하지 않은 나머지를 맨 뒤에 둔다. 판별이 빠진 조각은 '있음'으로 둔다(함부로 빼지 않는다).
# 예: 위 5개 중 2개만 답이 있고 다음 5개 중 1개가 답이 있으면 위 5개 = [있음 2, 2차 있음 1, 1차 없음 2].
def decide_order(
    ranking: list[int], first: dict[int, bool], second: dict[int, bool]
) -> list[int]:
    judged = {**first, **second}
    accepted = [index for index in ranking if judged.get(index) is True]
    rejected = [index for index in ranking if judged.get(index) is False]
    unjudged = [index for index in ranking if index not in judged]
    return accepted + rejected + unjudged


# 문항 하나를 판별한다. 위 5개가 모두 '있음'이면 1차에서 끝나고, 하나라도 '없음'이면 다음 5개를 한 번 더 본다.
# 예: check_targets가 문항마다 스레드로 부른다. 돌려주는 값은 (새 순위, 문항별 Luna 기록).
def check_question(
    question: str,
    ranking: list[int],
    checker,
    search_corpus: SearchCorpus,
    top_k: int,
    refetch: int,
) -> tuple[list[int], dict]:
    chunks = search_corpus.chunks
    first_indices = ranking[:top_k]
    first_call = checker.check(
        build_check_messages(
            question, [chunks[i] for i in first_indices], search_corpus
        )
    )
    first = _to_index_labels(first_indices, first_call.labels)
    calls = [first_call]
    second: dict[int, bool] = {}
    if not all(first.values()):
        second_indices = ranking[top_k : top_k + refetch]
        if second_indices:
            second_call = checker.check(
                build_check_messages(
                    question, [chunks[i] for i in second_indices], search_corpus
                )
            )
            second = _to_index_labels(second_indices, second_call.labels)
            calls.append(second_call)
    new_ranking = decide_order(ranking, first, second)
    record = {
        "calls": sum(call.source == "api" for call in calls),
        "rounds": len(calls),
        "latency_ms": round(sum(call.latency_ms for call in calls), 1),
        "input_tokens": sum(call.input_tokens for call in calls),
        "output_tokens": sum(call.output_tokens for call in calls),
        "first": [
            {"chunk_id": chunks[i].chunk_id, "has_answer": first[i]}
            for i in first_indices
        ],
        "second": [
            {"chunk_id": chunks[i].chunk_id, "has_answer": v} for i, v in second.items()
        ],
        "top5_changed": new_ranking[:top_k] != ranking[:top_k],
    }
    return new_ranking, record


# 위 조각들을 '앞뒤 1조각씩 붙인' 입력 조각으로 바꾼다. 같은 지문은 겹치는 범위를 하나로 잇고, 순위 순서를 지킨다.
# 예: 답이 옆 조각에 있어서 입력에서 빠지던 문항을 살린다(dev 298 → 309).
def to_neighbor_chunks(
    top_chunks: list[Chunk], search_corpus: SearchCorpus, width: int
) -> list[Chunk]:
    positions_by_context: dict[str, set[int]] = {}
    for chunk in top_chunks:
        context_chunks = search_corpus.chunks_by_context[chunk.context_id]
        position = next(
            i for i, c in enumerate(context_chunks) if c.chunk_id == chunk.chunk_id
        )
        window = range(
            max(0, position - width), min(len(context_chunks), position + width + 1)
        )
        positions_by_context.setdefault(chunk.context_id, set()).update(window)
    pieces = []
    for context_id, positions in positions_by_context.items():
        pieces.extend(
            _to_contiguous_pieces(
                search_corpus.chunks_by_context[context_id], positions
            )
        )
    return pieces


# 실행 결과 한 줄을 새 순위·입력 방식으로 다시 만든다. 지연에는 Luna 시간을 더한다.
# 예: build_output_rows가 출력 실행마다 부른다.
def build_row(
    run_spec: RunSpec,
    target: EvaluationTarget,
    ranking: list[int],
    is_neighbor_input: bool,
    base_row: dict,
    luna_record: dict | None,
    packer: ServicePacker,
    resources: SearchResources,
) -> dict:
    chunks = resources.search_corpus.chunks
    top_k = resources.settings.common["retrieval"]["final_top_k"]
    top_chunks = [chunks[i] for i in ranking[:top_k]]
    if is_neighbor_input:
        top_chunks = to_neighbor_chunks(
            top_chunks, resources.search_corpus, NEIGHBOR_WIDTH
        )
    packed_input = packer.pack(target.persona, target.question.question, top_chunks)
    scored = [
        ScoredChunk(index, float(len(ranking) - rank))
        for rank, index in enumerate(ranking)
    ]
    luna_ms = luna_record["latency_ms"] if luna_record else 0.0
    row = build_result_row(
        run_spec,
        target,
        scored,
        packed_input,
        base_row["retrieval_ms"] + luna_ms,
        resources,
    )
    if luna_record is not None:
        row["luna"] = luna_record
    return row


# 실행 결과 줄들의 바뀐 문항 수를 센다(같은 문항 기준 X→O, O→X).
# 예: 기준 실행 대비 Hit@5와 정답 구절 입력이 각각 몇 문항 바뀌었는지.
def count_changes(rows: list[dict], base_rows: list[dict], field: str) -> dict:
    base_by_id = {row["id"]: row for row in base_rows}
    changes = {"x_to_o": 0, "o_to_x": 0}
    for row in rows:
        before, after = bool(base_by_id[row["id"]][field]), bool(row[field])
        if not before and after:
            changes["x_to_o"] += 1
        if before and not after:
            changes["o_to_x"] += 1
    return changes


# Luna 호출 수·지연·토큰·비용을 요약한다.
# 예: 실행이 끝나면 화면과 luna-summary-<묶음>.json에 쓴다.
def summarize_luna(records: list[dict]) -> dict:
    latencies = [record["latency_ms"] for record in records] or [0.0]
    input_tokens = sum(record["input_tokens"] for record in records)
    output_tokens = sum(record["output_tokens"] for record in records)
    cost = (
        input_tokens * PRICE_PER_MILLION_TOKENS["input"]
        + output_tokens * PRICE_PER_MILLION_TOKENS["output"]
    ) / 1_000_000
    return {
        "questions": len(records),
        "api_calls": sum(record["calls"] for record in records),
        "second_round_questions": sum(record["rounds"] == 2 for record in records),
        "top5_changed_questions": sum(record["top5_changed"] for record in records),
        "luna_p50_ms": round(float(np.percentile(latencies, 50)), 1),
        "luna_p95_ms": round(float(np.percentile(latencies, 95)), 1),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": round(cost, 4),
    }


# 기준 실행 결과를 읽어 Luna 폴백 실행 세 개를 쓴다.
# 예: python -m research.experiments.jeongro.261208-learned-rag.luna_fallback
#     --base-run tuned_hybrid_rerank_rrf_k10_w2 --sets dev --runs-dir <runs 폴더>
def main() -> None:
    arguments = _parse_arguments()
    if "final" in arguments.sets:
        if not arguments.i_confirm_frozen:
            raise ValueError("final은 설정 동결 뒤 --i-confirm-frozen으로만 연다")
        unseal_final()
    if not arguments.dry_run and not arguments.skip_luna:
        env_path = load_api_key(arguments.env_file)
        print(f"키: {env_path or '환경변수'}에서 읽음(값은 출력하지 않음)", flush=True)
    settings = load_settings()
    base_spec = _find_run_spec(settings, arguments.base_run)
    search_corpus = build_search_corpus(load_corpus(), Inputs().tokenizer)
    resources = SearchResources(settings, search_corpus, {}, None)  # 모델은 쓰지 않는다
    prompt = community_inputs.load_prompt(arguments.prompt)
    packer = ServicePacker(prompt, settings.common["packing"]["max_input_tokens"])
    top_k = settings.common["retrieval"]["final_top_k"]
    output_specs = {
        "w1": replace(base_spec, name=f"{base_spec.name}-w1"),
        "luna": replace(base_spec, name=f"{base_spec.name}-luna"),
        "luna_w1": replace(base_spec, name=f"{base_spec.name}-luna-w1"),
    }
    for set_name, targets in load_targets(
        settings, prompt, arguments.sets, None
    ).items():
        base_rows = _read_jsonl(
            arguments.runs_dir / base_spec.name / f"{set_name}.jsonl"
        )
        base_by_id = {row["id"]: row for row in base_rows}
        rankings = {
            target.question.question_id: _to_indices(
                base_by_id[target.question.question_id], resources
            )
            for target in targets
        }
        if arguments.dry_run:
            _print_dry_run(targets, rankings, search_corpus, top_k, arguments)
            continue
        if arguments.skip_luna:  # Luna 없이 '앞뒤 붙이기' 입력만 만든다(API 안 씀)
            neighbor_rows = [
                build_row(
                    output_specs["w1"],
                    t,
                    rankings[t.question.question_id],
                    True,
                    base_by_id[t.question.question_id],
                    None,
                    packer,
                    resources,
                )
                for t in targets
            ]
            _write_outputs(
                arguments.runs_dir, output_specs, {"w1": neighbor_rows}, set_name
            )
            _print_summary(
                base_spec.name,
                base_rows,
                output_specs,
                {"w1": neighbor_rows},
                None,
                set_name,
            )
            continue
        checker = LunaChecker(
            arguments.model,
            arguments.effort,
            arguments.runs_dir / output_specs["luna"].name / "luna-cache.jsonl",
        )
        checked = _check_targets(
            targets, rankings, checker, search_corpus, top_k, arguments
        )
        outputs = {
            "w1": [
                build_row(
                    output_specs["w1"],
                    t,
                    rankings[t.question.question_id],
                    True,
                    base_by_id[t.question.question_id],
                    None,
                    packer,
                    resources,
                )
                for t in targets
            ],
            "luna": [
                build_row(
                    output_specs["luna"],
                    t,
                    checked[t.question.question_id][0],
                    False,
                    base_by_id[t.question.question_id],
                    checked[t.question.question_id][1],
                    packer,
                    resources,
                )
                for t in targets
            ],
            "luna_w1": [
                build_row(
                    output_specs["luna_w1"],
                    t,
                    checked[t.question.question_id][0],
                    True,
                    base_by_id[t.question.question_id],
                    checked[t.question.question_id][1],
                    packer,
                    resources,
                )
                for t in targets
            ],
        }
        luna_summary = summarize_luna([record for _, record in checked.values()])
        _write_outputs(arguments.runs_dir, output_specs, outputs, set_name)
        _print_summary(
            base_spec.name, base_rows, output_specs, outputs, luna_summary, set_name
        )
        _write_json(
            arguments.runs_dir
            / output_specs["luna"].name
            / f"luna-summary-{set_name}.json",
            {
                "model": arguments.model,
                "effort": arguments.effort,
                "prompt_version": PROMPT_VERSION,
                **luna_summary,
            },
        )


# 명령줄 인자를 읽는다.
# 예: main이 처음에 부른다.
def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-run", default="tuned_hybrid_rerank_rrf_k10_w2")
    parser.add_argument(
        "--sets", nargs="+", default=["dev"], choices=["dev", "holdout", "final"]
    )
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--effort",
        default=DEFAULT_EFFORT,
        choices=["none", "low", "medium", "high", "xhigh", "max"],
    )
    parser.add_argument(
        "--refetch", type=int, default=5, help="다시 가져와 판별할 후보 수"
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--prompt", default=community_inputs.PROMPT)
    parser.add_argument(
        "--dry-run", action="store_true", help="호출 없이 호출 수·토큰·비용만 센다"
    )
    parser.add_argument(
        "--skip-luna", action="store_true", help="Luna 없이 앞뒤 붙이기 입력만 만든다"
    )
    parser.add_argument(
        "--i-confirm-frozen", action="store_true", help="설정 동결 뒤 final을 열 때만"
    )
    return parser.parse_args()


# 문항들을 스레드로 판별한다. 키·모델 오류가 나면 전체를 멈춘다(끝난 판별은 캐시에 남는다).
# 예: main이 묶음마다 부른다.
def _check_targets(targets, rankings, checker, search_corpus, top_k, arguments) -> dict:
    def check_one(target):
        question_id = target.question.question_id
        return question_id, check_question(
            target.question.question,
            rankings[question_id],
            checker,
            search_corpus,
            top_k,
            arguments.refetch,
        )

    checked = {}
    with ThreadPoolExecutor(max_workers=arguments.workers) as pool:
        for number, (question_id, result) in enumerate(pool.map(check_one, targets), 1):
            checked[question_id] = result
            if number % 50 == 0 or number == len(targets):
                print(f"  판별 {number}/{len(targets)}", flush=True)
    return checked


# 호출 없이 1차 판별 입력 크기와 최대 비용을 센다(2차는 모든 문항에서 일어난다고 가정한 상한).
# 예: --dry-run
def _print_dry_run(targets, rankings, search_corpus, top_k, arguments) -> None:
    tokenizer = Inputs().tokenizer
    first_tokens = []
    for target in targets:
        indices = rankings[target.question.question_id][:top_k]
        messages = build_check_messages(
            target.question.question,
            [search_corpus.chunks[i] for i in indices],
            search_corpus,
        )
        text = "\n".join(message["content"] for message in messages)
        first_tokens.append(len(tokenizer.encode(text).ids))
    per_call = float(np.mean(first_tokens))
    max_calls = len(targets) * 2
    max_cost = (
        max_calls * per_call * PRICE_PER_MILLION_TOKENS["input"]
        + max_calls * 1000 * PRICE_PER_MILLION_TOKENS["output"]
    ) / 1_000_000
    print(
        f"[dry-run] 문항 {len(targets)} | 호출 {len(targets)}~{max_calls}회 | "
        f"1차 입력 평균 {per_call:.0f}토큰(Qwen 토크나이저 기준, 대략) | "
        f"최대 비용 약 ${max_cost:.2f}(출력 1,000토큰/호출로 크게 잡음)",
        flush=True,
    )


# 출력 실행 세 개의 결과 파일을 쓴다.
# 예: runs/<기준>-luna/dev.jsonl
def _write_outputs(
    runs_dir: Path, output_specs: dict, outputs: dict, set_name: str
) -> None:
    for key, rows in outputs.items():
        path = runs_dir / output_specs[key].name / f"{set_name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as stream:
            stream.writelines(
                json.dumps(row, ensure_ascii=False) + "\n" for row in rows
            )


# 기준 실행과 출력 실행의 요약을 한 화면에 찍는다.
# 예: main이 묶음마다 부른다.
def _print_summary(
    base_name, base_rows, output_specs, outputs, luna_summary, set_name
) -> None:
    base = summarize_rows(base_rows)
    print(
        f"\n[{set_name}] 기준 {base_name}: Hit@5 {base['hit_at_5']} | "
        f"정답구절입력 {base['answer_packed']} | p50 {base['p50_ms']}ms",
        flush=True,
    )
    for key, rows in outputs.items():
        summary = summarize_rows(rows)
        hit = count_changes(rows, base_rows, "hit_at_5")
        answer = count_changes(rows, base_rows, "answer_packed")
        print(
            f"  {output_specs[key].name}: Hit@5 {summary['hit_at_5']} "
            f"(X→O {hit['x_to_o']}, O→X {hit['o_to_x']}) | 정답구절입력 {summary['answer_packed']} "
            f"(X→O {answer['x_to_o']}, O→X {answer['o_to_x']}) | 입력토큰 평균 {summary['mean_input_tokens']} | "
            f"p50 {summary['p50_ms']}ms p95 {summary['p95_ms']}ms",
            flush=True,
        )
    if luna_summary is not None:
        print(f"  Luna: {json.dumps(luna_summary, ensure_ascii=False)}", flush=True)


# 결과 줄의 순위 칸(ranked)을 조각 번호 목록으로 되돌린다.
# 예: 기준 실행의 상위 20 후보.
def _to_indices(base_row: dict, resources: SearchResources) -> list[int]:
    if base_row.get("error"):
        raise ValueError(f"{base_row['id']}: 기준 실행에서 실패한 문항이다")
    chunk_index_by_id = resources.get_chunk_index_by_id()
    return [chunk_index_by_id[ranked["chunk_id"]] for ranked in base_row["ranked"]]


# P1… 판별 결과를 조각 번호 판별로 바꾼다. 빠진 번호는 '있음'으로 둔다(함부로 빼지 않는다).
# 예: [P1 있음, P2 없음] → {조각3: True, 조각8: False}
def _to_index_labels(indices: list[int], labels: dict[str, bool]) -> dict[int, bool]:
    return {
        index: labels.get(f"P{number}", True)
        for number, index in enumerate(indices, start=1)
    }


# 응답 본문에서 P1… 판별을 꺼낸다.
# 예: {"passages": [{"id": "P1", "has_answer": true}]} → {"P1": True}
def _parse_labels(body: dict) -> dict[str, bool]:
    content = body["choices"][0]["message"]["content"]
    passages = json.loads(content)["passages"]
    return {item["id"].strip(): bool(item["has_answer"]) for item in passages}


# 오류 응답의 메시지만 꺼낸다(요청 헤더·키는 들어 있지 않다).
# 예: 401이면 "Incorrect API key provided…"
def _error_message(response: httpx.Response) -> str:
    try:
        return str(response.json().get("error", {}).get("message", ""))[:300]
    except ValueError:
        return response.text[:300]


# 같은 지문 안의 조각 번호들을 이어진 범위마다 조각 하나로 합친다.
# 예: {0, 1, 3} → [조각0~1, 조각3]
def _to_contiguous_pieces(
    context_chunks: list[Chunk], positions: set[int]
) -> list[Chunk]:
    pieces, run = [], []
    for position in sorted(positions):
        if run and position != run[-1] + 1:
            pieces.append(_merge_chunks(context_chunks[run[0] : run[-1] + 1]))
            run = []
        run.append(position)
    if run:
        pieces.append(_merge_chunks(context_chunks[run[0] : run[-1] + 1]))
    return pieces


# 이어진 조각들을 조각 하나로 합친다. 시작 위치는 첫 조각의 것이다(정답 구절 위치 계산이 그대로 맞는다).
# 예: _to_contiguous_pieces가 부른다.
def _merge_chunks(chunks: list[Chunk]) -> Chunk:
    head = chunks[0]
    chunk_id = (
        head.chunk_id
        if len(chunks) == 1
        else f"{head.chunk_id}~{chunks[-1].chunk_id.split('#')[-1]}"
    )
    return Chunk(
        chunk_id,
        head.context_id,
        head.doc_id,
        head.title,
        "".join(c.text for c in chunks),
        head.start,
    )


# 설정에서 기준 실행을 찾는다.
# 예: --base-run tuned_hybrid_rerank_rrf_k10_w2
def _find_run_spec(settings, run_name: str) -> RunSpec:
    run_specs = {run_spec.name: run_spec for run_spec in list_run_specs(settings)}
    if run_name not in run_specs:
        raise ValueError(f"{run_name}: config.yaml에 없는 실행이다")
    return run_specs[run_name]


# 캐시 파일을 읽는다. 없으면 빈 캐시.
# 예: LunaChecker가 만들어질 때.
def _read_cache(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    return {row["key"]: {"labels": row["labels"]} for row in _read_jsonl(path)}


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
