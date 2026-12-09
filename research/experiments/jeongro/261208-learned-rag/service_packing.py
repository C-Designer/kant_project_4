"""검색 조각을 서비스 ReplyModel.pack 그대로 모델 입력(v5 페르소나, 입력 3,584토큰)에 넣고 근거가 들어갔는지 센다.
pack은 서비스 코드를 직접 부른다. 공통 계획의 '서비스 입력 조립 재사용'을 글자 그대로 지키려는 것이다."""

from dataclasses import dataclass

from langchain_core.documents import Document

from research.evaluation.run_dev import Inputs
from src.dead_community.rag.service import ReplyModel

from .rag_data import Chunk, Question, SearchCorpus, find_answer_spans


# 입력에 실제로 들어간 조각 하나. kept_characters는 앞에서부터 들어간 글자 수다(잘렸으면 원문보다 짧다).
# 예: 정답 구절이 잘린 조각 안에 남았는지 볼 때.
@dataclass(frozen=True)
class PackedChunk:
    evidence_id: str
    chunk: Chunk
    kept_characters: int

    # 조각이 잘렸는지 돌려준다.
    # 예: 문항별 결과에 '잘림'을 남길 때.
    @property
    def is_truncated(self) -> bool:
        return self.kept_characters < len(self.chunk.text)


# 모델에 보낼 메시지와 들어간 조각, 입력 토큰 수.
# 예: 판정기에 넘길 문항별 입력 파일을 쓸 때.
@dataclass(frozen=True)
class PackedInput:
    messages: list[dict]
    packed_chunks: list[PackedChunk]
    input_tokens: int


# 서비스 ReplyModel.pack을 검색 실험에서 부르는 얇은 껍데기.
# 예: ServicePacker(load_prompt(), 3584).pack("short_anon", 질문, 상위_5_조각)
class ServicePacker:
    # ReplyModel.pack이 쓰는 두 값(prompt, inputs)만 갖춘다. 한도는 서비스 설정값을 넣는다.
    # 예: 실행 하나에서 한 번 만든다.
    def __init__(self, prompt: dict, max_input_tokens: int):
        self.prompt = prompt
        self.inputs = Inputs()
        self.inputs.cap = max_input_tokens

    # 게시글 질문 하나에 검색 조각을 서비스와 같은 규칙으로 넣는다. 한도를 넘으면 마지막 조각을 자른다.
    # 예: 공통 계획의 '게시글·대상 댓글에 질문, 부모 null, 주변 댓글 []' 입력을 만들 때.
    def pack(self, persona: str, question: str, chunks: list[Chunk]) -> PackedInput:
        thread = {"post": question, "target": question, "parent": None, "recent": []}
        documents = [_to_document(chunk) for chunk in chunks]
        # ReplyModel.pack은 self.prompt·self.inputs만 쓴다. 이 객체를 self로 넘겨 서비스 코드를 그대로 쓴다
        messages, evidence = ReplyModel.pack(self, persona, thread, documents)
        packed_chunks = [
            PackedChunk(snippet["id"], chunk, len(snippet["text"]))
            for snippet, chunk in zip(evidence, chunks)
        ]
        return PackedInput(messages, packed_chunks, self.inputs.length(messages))


# 정답 지문(지정 ID)의 조각이 하나라도 입력에 들어갔으면 True. 공통 지표 '입력 ID Hit'와 같다.
# 예: 문항별 결과의 packed_context_id_hit.
def is_context_packed(question: Question, packed_input: PackedInput) -> bool:
    return any(
        packed.chunk.context_id == question.context_id
        for packed in packed_input.packed_chunks
    )


# 정답 지문 안의 정답 구절이 입력에 통째로 들어갔으면 True. 판정기 없이 보는 대리 지표다.
# 예: 판정기를 돌리기 전에 설정을 빠르게 고를 때(지정 지문 밖 근거는 못 센다).
def is_answer_packed(
    question: Question, packed_input: PackedInput, search_corpus: SearchCorpus
) -> bool:
    kept_ranges = [
        (packed.chunk.start, packed.chunk.start + packed.kept_characters)
        for packed in packed_input.packed_chunks
        if packed.chunk.context_id == question.context_id
    ]
    context_text = search_corpus.context_texts[question.context_id]
    answer_spans = find_answer_spans(question.answer_text, context_text)
    return any(_is_span_covered(span, kept_ranges) for span in answer_spans)


# 정답 구절 글자가 어느 조각이든 입력에 그대로 있으면 True. 지정 지문 밖 근거까지 세는 느슨한 대리 지표다.
# 예: 같은 내용이 다른 지문에 실린 경우를 함께 볼 때.
def is_answer_text_anywhere(question: Question, packed_input: PackedInput) -> bool:
    return any(
        question.answer_text in packed.chunk.text[: packed.kept_characters]
        for packed in packed_input.packed_chunks
    )


# 조각을 서비스가 쓰는 LangChain Document 모양으로 바꾼다.
# 예: ServicePacker.pack이 조각마다 부른다.
def _to_document(chunk: Chunk) -> Document:
    return Document(
        page_content=chunk.text, metadata={"id": chunk.context_id, "title": chunk.title}
    )


# 글자 범위 span이 이어진 입력 범위들로 빈틈없이 덮이는지 본다.
# 예: 정답 구절이 두 조각에 걸쳐 있으면 두 조각이 다 들어가야 True.
def _is_span_covered(span: tuple[int, int], kept_ranges: list[tuple[int, int]]) -> bool:
    covered_until = span[0]
    for range_start, range_end in sorted(kept_ranges):
        if range_start <= covered_until < range_end:
            covered_until = range_end
    return covered_until >= span[1]
