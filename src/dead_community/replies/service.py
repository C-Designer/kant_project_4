"""답글 한 건 만들기: 검색어 → 검색 → 입력 조립 → 생성 → 출처 표시."""
import re
from contextlib import nullcontext

_SPEAKER_PREFIX = re.compile(r"^(?:내 이전 댓글|상대):\s*")


def _strip_speaker(text):
    return _SPEAKER_PREFIX.sub("", text).strip() if text else ""


class ReplyService:
    """retrieve(query) -> docs, pack(role, context, docs) -> (messages, evidence),
    llm은 check()와 complete(messages)를 가진 객체, tracer는 Langfuse 또는 None."""

    def __init__(self, retrieve, pack, llm, tracer, retriever_name, model_name, personas=None):
        self.retrieve = retrieve
        self.pack = pack
        self.llm = llm
        self.tracer = tracer
        self.retriever_name = retriever_name
        self.model_name = model_name
        self.personas = personas or {}

    def observe(self, **fields):
        return self.tracer.start_as_current_observation(**fields) if self.tracer else nullcontext()

    def __call__(self, role, context):
        # 엔드포인트가 없으면 검색도 span도 시작하지 않는다(작업자가 오류를 가른다).
        self.llm.check()
        query = context["target"]
        if len(query.split()) < 6:
            parent_query = _strip_speaker(context.get("parent"))
            query = " ".join(dict.fromkeys(s for s in (query, parent_query, context["post"]) if s))
        with self.observe(name="community-reply", input=context["target"]):
            with self.observe(name=self.retriever_name, as_type="retriever", input=query) as span:
                docs = self.retrieve(query)
                if span:
                    span.update(output=[d.metadata for d in docs])
            messages, evidence = self.pack(role, context, docs)
            persona = self.personas.get(role, {})
            sampling = {k: persona[k] for k in ("temperature", "top_p") if k in persona}
            with self.observe(name="persona-reply", as_type="generation", model=self.model_name, input=messages) as gen:
                answer = self.llm.complete(messages, **sampling) if sampling else self.llm.complete(messages)
                if gen:
                    gen.update(output=answer)
        sources = [dict(e, context_id=doc.metadata["id"], cited="[" + e["id"] + "]" in answer)
                   for e, doc in zip(evidence, docs)]
        return answer, sources
