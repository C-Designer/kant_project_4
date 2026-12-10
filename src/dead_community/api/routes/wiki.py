"""위키 자료 목록과 공개 인용 발췌."""
from typing import Literal

from fastapi import HTTPException, Query, Request
from fastapi.responses import RedirectResponse

from ...corpus import wiki as corpus_wiki
from ..schemas import Topic


def add_routes(api):
    @api.get("/api/wiki")
    def catalog(request: Request, q: str = Query("", max_length=100), category: Topic | None = None,
                sort: Literal["latest", "title", "relevance"] = "latest", page: int = Query(1, ge=1, le=100000),
                scope: Literal["cited", "corpus"] = "cited",
                page_size: int = Query(18, ge=1, le=50)):
        if scope == "corpus":
            return corpus_wiki.catalog(q, category=category or "", sort="title" if sort == "title" else "relevance",
                                       page=page, page_size=page_size)
        return request.app.state.store.wiki_catalog(
            q=q.strip(), category=category or "", sort=sort, page=page, page_size=page_size
        )

    @api.get("/api/wiki/doc/{doc_id}")
    def original(doc_id: str):
        result = corpus_wiki.original(doc_id)
        if result is None:
            raise HTTPException(404, "수록 원문을 찾을 수 없습니다.")
        return result

    @api.get("/api/wiki/{post}/{reply}/{source_id}")
    def cited_source(post: int, reply: int, source_id: str, request: Request):
        source = request.app.state.store.cited_source(post, reply, source_id)
        doc_id = corpus_wiki.document_id_for_context(source.pop("context_id", None))
        if doc_id:
            source["doc_id"] = doc_id
        return source

    @api.get("/wiki/cite/{target}/{persona}/{source_id}", include_in_schema=False)
    def citation_link(target: int, persona: str, source_id: str, request: Request):
        post, reply = request.app.state.store.citation_reply(target, persona, source_id)
        return RedirectResponse(f"/wiki/{post}/{reply}/{source_id}")
