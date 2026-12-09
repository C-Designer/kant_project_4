"""후보 3(서비스용): 게시판 대화(원글·부모·대상 댓글)를 검색어 한 문장으로 바꾼다. 찾아볼 사실이 없으면 검색하지 않는다.
dev 비교(원래 질문으로 검색, 공통값 rewrite: false)에는 쓰지 않는다. 공통 계획 5단계 '짧은 댓글·대댓글 보완 검색' 확인용이다."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from research.evaluation.run_dev import Inputs
from scripts.freeze_splits import read_rows

from .endpoint import EndpointChatModel, EndpointError
from .rag_data import build_index_texts, build_search_corpus, load_corpus
from .retrievers import Bm25Retriever
from .settings import load_settings

THREADS_PATH = Path("research/evaluation/dev/community-threads.jsonl")
NO_SEARCH = "검색 안 함"
REWRITE_SYSTEM = "너는 국회·입법·선거·정당 익명 게시판의 검색어를 만든다."
REWRITE_TEMPLATE = """[원글]
{post}

[부모 댓글]
{parent}

[대상 댓글]
{target}

대상 댓글이 묻는 내용을 원글·부모 댓글의 맥락으로 채워 검색어 한 문장으로 써라. '그거', '거기' 같은 말은 실제 대상으로 바꿔라.
대상 댓글이 감상·잡담이라 찾아볼 사실이 없으면 '{no_search}'만 써라. 검색어 한 문장만 출력해라."""
SERVICE_SHORT_TARGET_WORDS = (
    6  # 서비스 규칙: 대상 댓글이 6어절 미만이면 부모·원글을 이어 붙인다
)


# 검색어와 그것을 만든 방법(model·rule). 검색하지 않으면 query가 None이다.
# 예: 엔드포인트가 실패하면 source가 rule이다.
@dataclass(frozen=True)
class RewrittenQuery:
    query: str | None
    source: str


# 서비스 ReplyModel.__call__의 검색어 규칙을 그대로 따른다.
# 예: 재작성과 비교하는 기준이고, 엔드포인트가 실패했을 때 대신 쓴다.
def build_rule_query(thread: dict) -> str:
    query = thread["target"]
    if len(query.split()) >= SERVICE_SHORT_TARGET_WORDS:
        return query
    parts = (query, thread.get("parent"), thread.get("post"))
    return " ".join(dict.fromkeys(part for part in parts if part))


# 재작성 요청 메시지를 만든다. 없는 칸은 '(없음)'으로 둔다.
# 예: rewrite_query가 부른다.
def build_rewrite_messages(thread: dict) -> list[dict]:
    user_message = REWRITE_TEMPLATE.format(
        post=thread.get("post") or "(없음)",
        parent=thread.get("parent") or "(없음)",
        target=thread["target"],
        no_search=NO_SEARCH,
    )
    return [
        {"role": "system", "content": REWRITE_SYSTEM},
        {"role": "user", "content": user_message},
    ]


# 모델 답을 검색어 한 줄로 다듬는다. '검색 안 함'이거나 비었으면 None.
# 예: 따옴표나 앞뒤 공백이 붙어 와도 검색어만 남긴다.
def parse_rewritten_query(answer: str) -> str | None:
    first_line = answer.strip().splitlines()[0] if answer.strip() else ""
    query = first_line.strip().strip("\"'“”‘’").strip()
    if not query or NO_SEARCH in query:
        return None
    return query


# 대화를 검색어로 바꾼다. 엔드포인트가 실패하면 서비스 규칙으로 돌아간다.
# 예: rewrite_query(thread, chat_model).query
def rewrite_query(thread: dict, chat_model: EndpointChatModel) -> RewrittenQuery:
    try:
        answer = chat_model.ask(build_rewrite_messages(thread))
    except EndpointError:
        return RewrittenQuery(build_rule_query(thread), "rule")
    return RewrittenQuery(parse_rewritten_query(answer), "model")


# dev 대화 6개로 규칙 검색어와 재작성 검색어를 비교한다(BM25 상위 5개에 지정 근거가 드는지).
# 예: python -m research.experiments.jeongro.261208-learned-rag.rewrite_query
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--endpoint-url", default=None, help="기본: .env의 HF_ENDPOINT_URL"
    )
    parser.add_argument(
        "--model", default=None, help="기본: config.yaml chunk_contexts.model"
    )
    arguments = parser.parse_args()
    settings = load_settings()
    generation = settings.experiment["chunk_contexts"]
    chat_model = EndpointChatModel(
        arguments.endpoint_url, arguments.model or generation["model"], generation
    )
    search_corpus = build_search_corpus(load_corpus(), Inputs().tokenizer)
    bm25 = Bm25Retriever(build_index_texts(search_corpus))
    for thread in read_rows(THREADS_PATH):
        print(
            json.dumps(
                _compare_queries(thread, chat_model, bm25, search_corpus),
                ensure_ascii=False,
            )
        )


# 대화 하나의 두 검색어와 각 검색어의 지정 근거 Hit@5를 돌려준다.
# 예: main이 대화마다 부른다.
def _compare_queries(
    thread: dict, chat_model, bm25: Bm25Retriever, search_corpus
) -> dict:
    rule_query = build_rule_query(thread)
    rewritten = rewrite_query(thread, chat_model)
    return {
        "id": thread["id"],
        "kind": thread["kind"],
        "evidence_ids": thread["evidence_ids"],
        "rule_query": rule_query,
        "rule_hit_at_5": _is_evidence_found(rule_query, thread, bm25, search_corpus),
        "rewritten_query": rewritten.query,
        "rewritten_source": rewritten.source,
        "rewritten_hit_at_5": _is_evidence_found(
            rewritten.query, thread, bm25, search_corpus
        ),
    }


# 검색어로 BM25 상위 5개에 지정 근거 지문이 드는지 본다. 근거가 없는 대화는 None.
# 예: '감상' 대화는 지정 근거가 없어서 검색하지 않는 쪽이 맞다.
def _is_evidence_found(
    query: str | None, thread: dict, bm25, search_corpus
) -> bool | None:
    if not thread["evidence_ids"] or query is None:
        return None
    top_context_ids = {
        search_corpus.chunks[s.index].context_id for s in bm25.search(query, 5)
    }
    return any(evidence_id in top_context_ids for evidence_id in thread["evidence_ids"])


if __name__ == "__main__":
    main()
