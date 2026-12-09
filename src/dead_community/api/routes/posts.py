"""글·댓글 읽기와 쓰기, 삭제, 답글 재시도, 공감."""
from typing import Literal

from fastapi import Request

from ..schemas import Comment, Password, Post, Reaction


def add_routes(api):
    @api.put("/api/posts/{post}/reactions/{kind}")
    def reaction(post: int, kind: Literal["like"], data: Reaction, request: Request):
        return request.app.state.store.react(post, request.state.viewer, kind, data.active)

    @api.get("/api/posts")
    def posts(request: Request):
        return request.app.state.store.listing(request.state.viewer)

    @api.get("/api/posts/{post}")
    def thread(post: int, request: Request):
        return request.app.state.store.detail(post, request.state.viewer)

    @api.post("/api/posts", status_code=201)
    def new_post(data: Post, request: Request):
        state = request.app.state
        ident = state.store.create(title=data.title, name=data.name, body=data.body, password=data.password,
                                   owner=request.state.viewer, prefix=request.state.prefix, category=data.category, tags=data.tags)
        state.wake.set()
        return {"id": ident}

    @api.post("/api/posts/{post}/comments", status_code=201)
    def new_comment(post: int, data: Comment, request: Request):
        state = request.app.state
        ident = state.store.create(post=post, parent=data.parent, name=data.name, body=data.body,
                                   password=data.password, owner=request.state.viewer, prefix=request.state.prefix)
        state.wake.set()
        return {"id": ident}

    @api.delete("/api/entries/{entry}")
    def delete(entry: int, data: Password, request: Request):
        request.app.state.store.delete(entry, data.password)
        return {"deleted": True}

    @api.post("/api/entries/{entry}/retry")
    def retry(entry: int, request: Request):
        state = request.app.state
        state.store.retry(entry, request.state.viewer)
        state.wake.set()
        return {"queued": True}
