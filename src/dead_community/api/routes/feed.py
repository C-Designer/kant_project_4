"""목록·활동·개요 조회와 페르소나 안내."""
from typing import Literal

from fastapi import Query, Request

from ...settings import get_settings
from ..schemas import Topic


def add_routes(api):
    @api.get("/api/community")
    def community(request: Request):
        return {"ai_configured": get_settings().endpoint_configured,
                "personas": [{"id": key, "nickname": value["nickname"], "description": value.get("description", "")}
                             for key, value in request.app.state.prompt["personas"].items()]}

    @api.get("/api/activity")
    def activity(request: Request):
        return request.app.state.store.activity(request.state.viewer)

    @api.get("/api/feed")
    def feed(request: Request,
             q: str = Query("", max_length=100),
             tag: list[Topic] = Query(default=[], max_length=5),
             category: Literal["assembly", "law", "election", "party", "free", ""] = "",
             view: Literal["all", "popular", "activity"] = "all",
             sort: Literal["latest", "comments", "popular", "active"] = "latest",
             page: int = Query(1, ge=1, le=100000),
             page_size: int = Query(20, ge=1, le=50)):
        return request.app.state.store.feed(request.state.viewer, q=q.strip(), category=category or None, tags=tag,
                                            view=view, sort=sort, page=page, page_size=page_size)

    @api.get("/api/overview")
    def overview(request: Request):
        return request.app.state.store.overview(request.state.viewer)
