"""답글 한 건 만들기: 검색어 → 검색 → 입력 조립 → 생성 → 출처 표시."""
import re
from contextlib import nullcontext

_SPEAKER_PREFIX = re.compile(r"^(?:내 이전 댓글|상대):\s*")
_SOURCE_REFERENCE = re.compile(r"\[[^\]\n]+\]\(ref:([sS][0-9]+)\)|\[([sS][0-9]+)\]")
_SOURCE_LINK = re.compile(r"\[[^\]\n]+\]\((/wiki/cite/[0-9]+/[a-z_]+/S[0-9]+)\)")
_REPEATED_WORD = re.compile(r"(?<!\w)([^\W\d_]+)(?:[ \t]+\1(?!\w)){3,}")
_REPEATED_REACTION = re.compile(r"([ㅋㅎㅠㅜ])\1{4,}")
_HANJA = re.compile(r"[\u3007\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f\U00030000-\U000323af]")
_NO_EVIDENCE_MAX_TOKENS = 64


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
            if not evidence:
                sampling["max_tokens"] = _NO_EVIDENCE_MAX_TOKENS
            with self.observe(name="persona-reply", as_type="generation", model=self.model_name, input=messages) as gen:
                answer = self.llm.complete(messages, **sampling)
                if _HANJA.search(answer):
                    messages, evidence = self.pack(role, dict(context, _retry_hanja=True), docs)
                    if not evidence:
                        sampling["max_tokens"] = _NO_EVIDENCE_MAX_TOKENS
                    answer = self.llm.complete(messages, **sampling)
                    if _HANJA.search(answer):
                        raise ValueError("Reply still contains Hanja after retry")
                answer = _REPEATED_WORD.sub(r"\1", answer)
                answer = _REPEATED_REACTION.sub(lambda match: match[1] * 4, answer)
                if not evidence and (_SOURCE_REFERENCE.search(answer) or _SOURCE_LINK.search(answer)):
                    answer = "지금 자료로는 확인하기 어려워요."
                if gen:
                    gen.update(output=answer)
        cited = {(match[1] or match[2]).upper() for match in _SOURCE_REFERENCE.finditer(answer)}
        links = set(_SOURCE_LINK.findall(answer))
        sources = [dict(e, context_id=doc.metadata["id"], cited=e["id"] in cited or e.get("link") in links)
                   for e, doc in zip(evidence, docs)]
        return answer, sources
