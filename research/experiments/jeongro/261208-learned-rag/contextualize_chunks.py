"""후보 3: 조각마다 '이 조각이 문서에서 무엇을 다루는지' 한두 문장을 LLM으로 만들어 jsonl에 쌓는다.
질문·정답은 보지 않고 조각과 앞뒤 조각만 본다. 끊기면 같은 명령을 다시 돌린다. 끝난 조각은 건너뛴다."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from research.evaluation.run_dev import Inputs

from .endpoint import EndpointChatModel, EndpointError
from .rag_data import Chunk, SearchCorpus, build_search_corpus, load_corpus
from .settings import load_settings

PROMPT_VERSION = "chunk-context-v1"
SYSTEM_MESSAGE = (
    "너는 검색 색인을 만드는 도우미다. 주어진 조각이 문서에서 무엇을 다루는지 "
    "검색에 쓸 설명만 쓴다."
)
USER_TEMPLATE = """[문서 제목]
{title}

[앞 조각]
{previous_text}

[이 조각]
{chunk_text}

[뒤 조각]
{next_text}

'이 조각'이 문서에서 무엇을 다루는지 한두 문장으로 써라. 주체·대상·제도·절차의 이름을 분명히 쓰고, 세 조각에 없는 사실은 쓰지 마라. 설명 문장만 출력해라."""
NO_NEIGHBOR = "(없음)"
MAX_SENTENCE_CHARACTERS = 300  # 색인 글이 조각 본문보다 길어지지 않게 자른다


# 조각 하나의 맥락 요청 메시지를 만든다. 앞뒤 조각은 같은 지문 안에서만 찾는다.
# 예: build_context_messages(search_corpus, chunk)
def build_context_messages(search_corpus: SearchCorpus, chunk: Chunk) -> list[dict]:
    previous_chunk, next_chunk = find_neighbor_chunks(search_corpus, chunk)
    user_message = USER_TEMPLATE.format(
        title=chunk.title,
        previous_text=previous_chunk.text if previous_chunk else NO_NEIGHBOR,
        chunk_text=chunk.text,
        next_text=next_chunk.text if next_chunk else NO_NEIGHBOR,
    )
    return [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": user_message},
    ]


# 같은 지문 안의 앞 조각과 뒤 조각을 돌려준다. 없으면 None.
# 예: 지문 첫 조각은 앞 조각이 없다.
def find_neighbor_chunks(
    search_corpus: SearchCorpus, chunk: Chunk
) -> tuple[Chunk | None, Chunk | None]:
    context_chunks = search_corpus.chunks_by_context[chunk.context_id]
    position = context_chunks.index(chunk)
    previous_chunk = context_chunks[position - 1] if position > 0 else None
    next_chunk = (
        context_chunks[position + 1] if position + 1 < len(context_chunks) else None
    )
    return previous_chunk, next_chunk


# 모델 답을 한 줄 맥락 문장으로 다듬는다. 비었으면 EndpointError(다음 실행에서 다시 만든다).
# 예: "설명: 이 조각은 …" 처럼 앞머리가 붙어도 한 줄로만 남긴다.
def clean_context_sentence(answer: str) -> str:
    sentence = " ".join(answer.split())
    if not sentence:
        raise EndpointError("빈 맥락 문장")
    return sentence[:MAX_SENTENCE_CHARACTERS]


# 이미 만든 조각 ID를 읽는다. 파일이 없으면 빈 집합.
# 예: 끊긴 뒤 다시 돌릴 때 끝난 조각을 건너뛴다.
def load_done_chunk_ids(contexts_path: Path) -> set[str]:
    if not contexts_path.is_file():
        return set()
    lines = contexts_path.read_text(encoding="utf-8").splitlines()
    return {json.loads(line)["chunk_id"] for line in lines if line.strip()}


# 남은 조각마다 맥락 문장을 받아 파일 끝에 한 줄씩 붙인다. (성공, 실패) 수를 돌려준다.
# 예: write_chunk_contexts(search_corpus, 남은_조각, chat_model, 경로, workers=4)
def write_chunk_contexts(
    search_corpus: SearchCorpus,
    pending_chunks: list[Chunk],
    chat_model: EndpointChatModel,
    contexts_path: Path,
    workers: int,
) -> dict[str, int]:
    counts = {"written": 0, "failed": 0}
    jobs = [(search_corpus, chunk, chat_model) for chunk in pending_chunks]
    contexts_path.parent.mkdir(parents=True, exist_ok=True)
    with open(contexts_path, "a", encoding="utf-8", newline="\n") as stream:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            # 호출은 여러 스레드가 하고, 파일 쓰기는 이 스레드 하나가 순서대로 한다
            for row in executor.map(_ask_context_row, jobs):
                _record_row(stream, counts, row)
    return counts


# 조각 하나의 맥락 문장을 받아 결과 줄을 만든다. 실패하면 줄 대신 None.
# 예: write_chunk_contexts가 일꾼 스레드에서 부른다.
def _ask_context_row(job: tuple) -> dict | None:
    search_corpus, chunk, chat_model = job
    try:
        answer = chat_model.ask(build_context_messages(search_corpus, chunk))
        sentence = clean_context_sentence(answer)
    except EndpointError:
        return None
    return {
        "chunk_id": chunk.chunk_id,
        "context_sentence": sentence,
        "prompt_version": PROMPT_VERSION,
        "model": chat_model.model,
    }


# 결과 줄을 파일에 쓰고 수를 센다. 실패는 쓰지 않는다(다음 실행에서 다시 만든다).
# 예: write_chunk_contexts가 결과마다 부른다.
def _record_row(stream, counts: dict[str, int], row: dict | None) -> None:
    if row is None:
        counts["failed"] += 1
        return
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    stream.flush()  # 끊겨도 끝난 줄은 남게 한다
    counts["written"] += 1


# 남은 조각을 모두 처리한다.
# 예: python -m research.experiments.jeongro.261208-learned-rag.contextualize_chunks --limit 20
def main() -> None:
    _load_dotenv_if_installed()
    arguments = _parse_arguments()
    settings = load_settings()
    context_settings = settings.experiment["chunk_contexts"]
    contexts_path = arguments.out or settings.output_dir / "chunk-contexts.jsonl"
    search_corpus = build_search_corpus(load_corpus(), Inputs().tokenizer)
    done_chunk_ids = load_done_chunk_ids(contexts_path)
    pending_chunks = [
        c for c in search_corpus.chunks if c.chunk_id not in done_chunk_ids
    ]
    pending_chunks = (
        pending_chunks[: arguments.limit] if arguments.limit else pending_chunks
    )
    chat_model = EndpointChatModel(
        arguments.endpoint_url,
        arguments.model or context_settings["model"],
        context_settings,
    )
    workers = arguments.workers or context_settings["workers"]
    counts = write_chunk_contexts(
        search_corpus, pending_chunks, chat_model, contexts_path, workers
    )
    remaining = len(search_corpus.chunks) - len(load_done_chunk_ids(contexts_path))
    print(
        json.dumps(
            {**counts, "remaining": remaining, "path": str(contexts_path)},
            ensure_ascii=False,
        )
    )


# 명령줄 인자를 읽는다.
# 예: main이 처음에 부른다.
def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--endpoint-url", default=None, help="기본: .env의 HF_ENDPOINT_URL"
    )
    parser.add_argument(
        "--model", default=None, help="기본: config.yaml chunk_contexts.model"
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="점검용: 앞 N개 조각만")
    return parser.parse_args()


# 팀 .env를 읽는다. python-dotenv가 없으면 환경변수만 쓴다.
# 예: 로컬에서 .env에 HF_ENDPOINT_URL·HF_TOKEN을 넣어 둔 경우.
def _load_dotenv_if_installed() -> None:
    try:
        from dotenv import (
            load_dotenv,
        )  # 팀 의존성이지만 Colab 전용 환경에는 없을 수 있다
    except ImportError:
        return
    load_dotenv()


if __name__ == "__main__":
    main()
