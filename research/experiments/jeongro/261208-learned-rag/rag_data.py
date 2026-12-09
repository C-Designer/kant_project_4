"""검색 실험이 쓰는 조각·질문·문서 분할과 임베딩 학습 묶음을 만든다. final 문항 파일은 읽지 않는다.
조각은 팀 BM25 기준선과 같은 256토큰·겹침 0이고, 지문 안 글자 위치를 함께 기억한다."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer

from research.evaluation.run_dev import Inputs
from research.evaluation.run_dev import chunks as cut_into_token_chunks
from scripts.freeze_splits import DATA, read_rows

from .retrievers import Bm25Retriever, ScoredChunk
from .settings import load_settings

SPLIT_DIR = Path("data/splits")
OPENABLE_SPLITS = ("train", "dev")
FINAL_PERSONAS_PATH = Path("research/evaluation/final/community-personas.jsonl")
CANDIDATE_FILES = {
    "train": "train_candidates.jsonl",
    "dev": "train_candidates.jsonl",
    "final": "test_candidates.jsonl",
}
_final_state = {
    "is_unsealed": False
}  # 설정 동결 뒤 --i-confirm-frozen을 준 실행만 final을 연다
# 학습 문서를 해시 순으로 세워 앞쪽을 검색기 점검용으로 뗀다. 문서 단위라 같은 지문이 양쪽에 안 간다
HOLDOUT_SALT = "jeongro-learned-rag-holdout-v1:"
# BM25 상위에 쓸 오답이 없으면 해시로 하나 고른다. 다시 돌려도 같은 조각이 나온다
NEGATIVE_SALT = "jeongro-learned-rag-negative-v1:"
CHUNK_MAX_TOKENS = 256  # 팀 chunks의 조각 크기(공통 body_max_tokens)


# 검색 단위인 조각 하나. start는 지문 안에서 조각이 시작하는 글자 위치다.
# 예: 정답 구절의 글자 범위가 실제 입력에 들어갔는지 셀 때.
@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    context_id: str
    doc_id: str
    title: str
    text: str
    start: int

    # 조각이 끝나는 글자 위치(다음 조각의 시작)를 돌려준다.
    # 예: 정답 시작 위치가 어느 조각 안에 있는지 찾을 때.
    @property
    def end(self) -> int:
        return self.start + len(self.text)


# 질문 하나와 정답 구절, 정답 지문의 위치.
# 예: 검색 결과에 정답 지문이 몇 위로 떴는지 셀 때.
@dataclass(frozen=True)
class Question:
    question_id: str
    question: str
    answer_text: str
    context_id: str
    doc_id: str


# 검색 대상 전체. 조각 목록, 지문 원문, 지문별 조각 묶음을 함께 둔다.
# 예: 검색기 색인, 정답 조각 찾기, 입력 넣기가 같은 조각 목록을 쓸 때.
@dataclass(frozen=True)
class SearchCorpus:
    chunks: list[Chunk]
    context_texts: dict[str, str]
    chunks_by_context: dict[str, list[Chunk]]


# 팀 말뭉치 전체를 조각으로 잘라 SearchCorpus로 돌려준다. overlap_tokens가 0이면 조각 순서·개수가 팀 run_dev 색인과 같다.
# 예: build_search_corpus(load_corpus(), Inputs().tokenizer), 겹침 비교는 build_search_corpus(…, overlap_tokens=32)
def build_search_corpus(
    corpus: list[dict], tokenizer: Tokenizer, overlap_tokens: int = 0
) -> SearchCorpus:
    all_chunks = []
    for context_row in corpus:
        all_chunks.extend(_cut_context(context_row, tokenizer, overlap_tokens))
    chunks_by_context = defaultdict(list)
    for chunk in all_chunks:
        chunks_by_context[chunk.context_id].append(chunk)
    context_texts = {row["context_id"]: row["context"] for row in corpus}
    return SearchCorpus(all_chunks, context_texts, dict(chunks_by_context))


# 팀 말뭉치(corpus.jsonl)를 읽는다. final 문서의 본문도 검색 대상이라 들어 있다(질문·정답은 없다).
# 예: 검색 색인을 만들 때.
def load_corpus() -> list[dict]:
    return read_rows(DATA / "corpus.jsonl")


# train·dev 분할의 문항을 팀 후보 파일에서 찾아 돌려준다. final은 열지 않는다.
# 예: load_questions("train")으로 임베딩 학습용·홀드아웃 문항을 만들 때.
def load_questions(split: str) -> list[Question]:
    if split == "final" and not _final_state["is_unsealed"]:
        raise ValueError("final 문항은 설정을 동결한 뒤 --i-confirm-frozen으로만 연다")
    if split not in (*OPENABLE_SPLITS, "final"):
        raise ValueError(f"{split} 문항은 이 실험에서 열지 않는다 (train·dev만 연다)")
    candidates = {row["id"]: row for row in read_rows(DATA / CANDIDATE_FILES[split])}
    split_rows = read_rows(SPLIT_DIR / f"{split}.jsonl")
    return [_to_question(candidates[row["question_id"]]) for row in split_rows]


# final 문항을 열 수 있게 한다. 설정 동결(test100-freeze.md) 뒤 --i-confirm-frozen을 준 실행에서만 부른다.
# 예: run_rag --sets final --i-confirm-frozen
def unseal_final() -> None:
    _final_state["is_unsealed"] = True


# 학습 문서를 해시 순으로 세워 앞쪽 holdout_ratio만큼을 홀드아웃으로 뗀다. (임베딩 학습용, 홀드아웃) 문항을 돌려준다.
# 예: 임베딩은 학습용 문서로만 학습하고, 모든 검색기를 홀드아웃 문항으로도 점검할 때.
def split_train_documents(
    train_questions: list[Question], holdout_ratio: float
) -> tuple[list[Question], list[Question]]:
    doc_ids = sorted(
        {question.doc_id for question in train_questions}, key=_hash_doc_id
    )
    holdout_doc_ids = set(doc_ids[: math.ceil(len(doc_ids) * holdout_ratio)])
    fit_questions = [q for q in train_questions if q.doc_id not in holdout_doc_ids]
    holdout_questions = [q for q in train_questions if q.doc_id in holdout_doc_ids]
    return fit_questions, holdout_questions


# 지문 안에서 정답 구절이 나오는 글자 범위를 모두 찾는다.
# 예: 정답이 지문에 두 번 나오면 둘 중 하나만 입력에 들어가도 근거가 들어간 것으로 볼 때.
def find_answer_spans(answer_text: str, context_text: str) -> list[tuple[int, int]]:
    spans = []
    start = context_text.find(answer_text)
    while start != -1:
        spans.append((start, start + len(answer_text)))
        start = context_text.find(answer_text, start + 1)
    return spans


# 정답 구절이 처음 시작하는 조각을 돌려준다. 못 찾으면 None.
# 예: 임베딩 학습의 정답 조각과 '답 조각 순위'를 정할 때.
def find_answer_chunk(question: Question, search_corpus: SearchCorpus) -> Chunk | None:
    context_text = search_corpus.context_texts[question.context_id]
    spans = find_answer_spans(question.answer_text, context_text)
    if not spans:
        return None
    answer_start = spans[0][0]
    for chunk in search_corpus.chunks_by_context[question.context_id]:
        if chunk.start <= answer_start < chunk.end:
            return chunk
    return None


# 검색 색인에 넣는 글을 만든다. 공통값(title_space_body)은 '제목 본문'이고, 맥락 문장이 있으면 그 사이에 둔다.
# 예: BM25·임베딩·리랭커가 모두 같은 글로 조각을 보게 할 때.
def to_index_text(chunk: Chunk, context_sentence: str | None = None) -> str:
    if context_sentence:
        return f"{chunk.title} {context_sentence} {chunk.text}"
    return f"{chunk.title} {chunk.text}"


# 조각 전체의 색인용 글을 만든다. 맥락 문장 표(조각 ID → 문장)가 없으면 제목+본문만 쓴다.
# 예: 후보 3(맥락 보강)과 기본 색인을 같은 함수로 만들 때.
def build_index_texts(
    search_corpus: SearchCorpus, context_sentences: dict[str, str] | None = None
) -> list[str]:
    sentences = context_sentences or {}
    return [to_index_text(c, sentences.get(c.chunk_id)) for c in search_corpus.chunks]


# 임베딩 학습용 (질문, 정답 조각, 헷갈리는 오답 조각) 묶음을 만든다. 오답은 학습용 문서 조각에서만 고른다.
# 예: train_embedding.py의 입력 파일을 만들 때. 조각 ID만 담아 기본·맥락 보강 학습에 같이 쓴다.
def build_training_triplets(
    fit_questions: list[Question],
    search_corpus: SearchCorpus,
    bm25: Bm25Retriever,
    hard_negative_depth: int,
) -> list[dict]:
    fit_doc_ids = {question.doc_id for question in fit_questions}
    triplets = []
    for question in fit_questions:
        positive_chunk = find_answer_chunk(question, search_corpus)
        if positive_chunk is None:
            continue
        negative_chunk, negative_source = _choose_hard_negative(
            question,
            search_corpus,
            bm25.search(question.question, hard_negative_depth),
            fit_doc_ids,
        )
        triplets.append(
            _to_triplet(question, positive_chunk, negative_chunk, negative_source)
        )
    return triplets


# 임베딩 학습 묶음 파일과 분할 요약을 <output_dir>/training/에 쓴다.
# 예: python -m research.experiments.jeongro.261208-learned-rag.rag_data
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir", type=Path, default=None, help="기본: config의 output_dir/training"
    )
    settings = load_settings()
    training = settings.experiment["embedding_training"]
    out_dir = parser.parse_args().out_dir or settings.output_dir / "training"
    search_corpus = build_search_corpus(load_corpus(), Inputs().tokenizer)
    train_questions = load_questions("train")
    fit_questions, holdout_questions = split_train_documents(
        train_questions, training["holdout_ratio"]
    )
    bm25 = Bm25Retriever(build_index_texts(search_corpus))
    triplets = build_training_triplets(
        fit_questions, search_corpus, bm25, training["hard_negative_depth"]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    triplets_path = out_dir / "triplets.jsonl"
    _write_jsonl(triplets_path, triplets)
    _write_lines(
        out_dir / "holdout-question-ids.txt", [q.question_id for q in holdout_questions]
    )
    summary = _summarize_split(
        search_corpus, fit_questions, holdout_questions, triplets
    )
    summary["triplets_sha256"] = hashlib.sha256(triplets_path.read_bytes()).hexdigest()
    (out_dir / "split-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


# 질문·정답 조각·오답 조각을 학습 파일 한 줄로 만든다.
# 예: build_training_triplets가 문항마다 부른다.
def _to_triplet(
    question: Question,
    positive_chunk: Chunk,
    negative_chunk: Chunk,
    negative_source: str,
) -> dict:
    return {
        "question_id": question.question_id,
        "anchor": question.question,
        "positive_chunk_id": positive_chunk.chunk_id,
        "negative_chunk_id": negative_chunk.chunk_id,
        "negative_source": negative_source,
    }


# BM25 상위에서 정답 지문이 아닌 첫 조각을 오답으로 고른다. 없으면 해시로 하나 고른다.
# 예: '같은 문서의 다른 지문'처럼 헷갈리는 오답을 학습에 넣을 때.
def _choose_hard_negative(
    question: Question,
    search_corpus: SearchCorpus,
    bm25_results: list[ScoredChunk],
    fit_doc_ids: set[str],
) -> tuple[Chunk, str]:
    for scored_chunk in bm25_results:
        chunk = search_corpus.chunks[scored_chunk.index]
        if _can_be_negative(chunk, question, fit_doc_ids):
            return chunk, "bm25"
    candidates = [
        c for c in search_corpus.chunks if _can_be_negative(c, question, fit_doc_ids)
    ]
    position = _hash_number(NEGATIVE_SALT + question.question_id) % len(candidates)
    return candidates[position], "hash"


# 이 조각을 이 질문의 오답으로 써도 되는지 본다.
# 예: 홀드아웃·dev·final 문서 조각이나 정답이 든 조각이 오답으로 들어가는 것을 막을 때.
def _can_be_negative(chunk: Chunk, question: Question, fit_doc_ids: set[str]) -> bool:
    if chunk.doc_id not in fit_doc_ids:
        return False  # 학습용 문서 밖 조각은 학습에 한 글자도 쓰지 않는다
    if chunk.context_id == question.context_id:
        return False
    return question.answer_text not in chunk.text  # 같은 답이 든 조각은 오답이 아니다


# 지문 하나를 조각으로 자르고 조각마다 시작 글자 위치를 붙인다. overlap_tokens가 0이면 팀 chunks 그대로다.
# 예: build_search_corpus가 지문마다 부른다.
def _cut_context(
    context_row: dict, tokenizer: Tokenizer, overlap_tokens: int = 0
) -> list[Chunk]:
    text = context_row["context"]
    pieces = (
        _cut_with_overlap(text, tokenizer, overlap_tokens)
        if overlap_tokens
        else _cut_without_overlap(text, tokenizer)
    )
    context_chunks = []
    for start, piece in pieces:
        if piece.strip():  # 팀 색인도 공백뿐인 조각은 뺀다
            context_chunks.append(
                _to_chunk(context_row, len(context_chunks), piece, start)
            )
    return context_chunks


# 팀 chunks로 겹침 없이 자르고 조각마다 시작 글자 위치를 붙인다.
# 예: 공통 설정(256토큰, overlap 0) 그대로 자를 때.
def _cut_without_overlap(text: str, tokenizer: Tokenizer):
    start = 0
    for piece in cut_into_token_chunks(text, tokenizer):
        yield start, piece
        start += len(piece)


# 조각 크기(256토큰)는 그대로 두고 앞 조각 끝의 overlap_tokens만큼 겹쳐 자른다(보폭 256-overlap). 끝을 정하는 규칙은 팀 chunks와 같다.
# 예: overlap 32면 다음 조각이 앞 조각의 마지막 32토큰부터 시작한다.
def _cut_with_overlap(text: str, tokenizer: Tokenizer, overlap_tokens: int):
    start = 0
    while start < len(text):
        offsets = tokenizer.encode(text[start:], add_special_tokens=False).offsets
        if not offsets:
            break
        end = start + offsets[min(CHUNK_MAX_TOKENS, len(offsets)) - 1][1]
        while (
            len(tokenizer.encode(text[start:end], add_special_tokens=False).ids)
            > CHUNK_MAX_TOKENS
        ):
            end -= 1
        if end <= start:
            raise ValueError("Invalid token offset")
        yield start, text[start:end]
        if end >= len(text):
            break
        piece_offsets = tokenizer.encode(
            text[start:end], add_special_tokens=False
        ).offsets
        next_token = max(1, len(piece_offsets) - overlap_tokens)
        next_start = (
            start + piece_offsets[next_token][0]
            if next_token < len(piece_offsets)
            else end
        )
        start = next_start if next_start > start else end


# 지문 한 줄과 조각 글로 Chunk를 만든다.
# 예: _cut_context가 조각마다 부른다.
def _to_chunk(context_row: dict, position: int, text: str, start: int) -> Chunk:
    return Chunk(
        chunk_id=f"{context_row['context_id']}#{position}",
        context_id=context_row["context_id"],
        doc_id=context_row["doc_id"],
        title=context_row["doc_title"],
        text=text,
        start=start,
    )


# 팀 후보 파일 한 줄을 Question으로 바꾼다.
# 예: load_questions가 문항마다 부른다.
def _to_question(candidate_row: dict) -> Question:
    return Question(
        question_id=candidate_row["id"],
        question=candidate_row["question"],
        answer_text=candidate_row["answer_text"],
        context_id=candidate_row["context_id"],
        doc_id=candidate_row["doc_id"],
    )


# 문서 ID를 홀드아웃 순서용 해시 문자열로 바꾼다.
# 예: split_train_documents의 정렬 기준.
def _hash_doc_id(doc_id: str) -> str:
    return hashlib.sha256((HOLDOUT_SALT + doc_id).encode("utf-8")).hexdigest()


# 문자열을 큰 정수로 바꾼다. 다시 돌려도 같은 값이 나온다.
# 예: 오답 조각을 해시로 고를 때.
def _hash_number(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


# 분할·학습 묶음 수를 요약한다.
# 예: main이 split-summary.json에 쓴다.
def _summarize_split(
    search_corpus: SearchCorpus,
    fit_questions: list[Question],
    holdout_questions: list[Question],
    triplets: list[dict],
) -> dict:
    return {
        "chunks": len(search_corpus.chunks),
        "fit_questions": len(fit_questions),
        "fit_docs": len({q.doc_id for q in fit_questions}),
        "holdout_questions": len(holdout_questions),
        "holdout_docs": len({q.doc_id for q in holdout_questions}),
        "triplets": len(triplets),
        "negative_sources": dict(Counter(t["negative_source"] for t in triplets)),
    }


# 줄마다 JSON 하나를 LF·UTF-8로 쓴다(Windows와 Colab에서 sha256이 같게).
# 예: triplets.jsonl을 쓸 때.
def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


# 문자열 목록을 한 줄씩 LF·UTF-8로 쓴다.
# 예: 홀드아웃 문항 ID 목록을 남길 때.
def _write_lines(path: Path, lines: list[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        stream.writelines(line + "\n" for line in lines)


if __name__ == "__main__":
    main()
