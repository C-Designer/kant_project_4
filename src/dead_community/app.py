"""Local single-worker community application."""
import hashlib
import ipaddress
import os
import re
import secrets
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .board.store import Board, BoardError
from .replies import worker as reply_worker

STATIC = Path(__file__).with_name("static")


class Password(BaseModel):
    password: str = Field(min_length=1, max_length=128)


class Comment(Password):
    @field_validator("password")
    @classmethod
    def nonblank_password(cls, value):
        if not value.strip():
            raise ValueError("삭제 비밀번호를 입력해 주세요.")
        return value

    name: str = Field(min_length=1, max_length=40)
    body: str = Field(min_length=1, max_length=4000)
    parent: int | None = Field(default=None, gt=0)

    @field_validator("name", "body", mode="before")
    @classmethod
    def trim(cls, value):
        return value.strip() if isinstance(value, str) else value


class Reaction(BaseModel):
    active: bool


class ReadNotifications(BaseModel):
    last_id: int = Field(ge=0)


Topic = Literal["assembly", "law", "election", "party", "free"]


class Post(Comment):
    tags: list[Topic] | None = Field(default=None, max_length=5)

    @field_validator("tags")
    @classmethod
    def unique_tags(cls, value):
        return list(dict.fromkeys(value)) if value is not None else None

    category: Literal["assembly", "law", "election", "party", "free"] = "free"
    title: str = Field(min_length=1, max_length=120)

    @field_validator("title", mode="before")
    @classmethod
    def trim_title(cls, value):
        return cls.trim(value)


def create_app(path=None, responder=None, worker=True):
    load_dotenv()
    prompt = yaml.safe_load(Path("prompts/community.yaml").read_text())
    store = None
    stop, wake = threading.Event(), threading.Event()
    limits = {}
    model = responder

    def load_model():
        nonlocal model
        if model is None:
            from .rag.service import ReplyModel

            model = ReplyModel(prompt)
        return model

    def run():
        while not stop.is_set():
            job = store.next_job()
            if job is None:
                wake.wait(1)
                wake.clear()
                continue
            target, role, _ = job
            for attempt in range(1, reply_worker.MAX_ATTEMPTS + 1):
                if stop.is_set():
                    return
                try:
                    reply_worker.process_reply(store, target, role, load_model, attempt)
                except reply_worker.TemporaryModelError:
                    if stop.wait(reply_worker.retry_delay(attempt)):
                        return
                else:
                    break

    @asynccontextmanager
    async def lifespan(app):
        nonlocal store
        remote = path is None and bool(os.getenv("VERCEL") or os.getenv("DATABASE_URL") or os.getenv("POSTGRES_URL"))
        if remote:
            from .board.postgres import deployed_board
            store = deployed_board()
        else:
            store = Board(path or os.getenv("BOARD_DB") or "outputs/community/board.sqlite3", prompt["personas"])
        app.state.store = store
        stop.clear()
        thread = threading.Thread(target=run, daemon=True)
        if worker and not remote:
            thread.start()
        yield
        stop.set()
        wake.set()
        if worker and not remote:
            thread.join()

    api = FastAPI(title="데드 커뮤니티", lifespan=lifespan)

    @api.middleware("http")
    async def identity(request, call_next):
        cookie = request.cookies.get("dc_browser", "")
        fresh = not re.fullmatch(r"[a-f0-9]{64}", cookie)
        if fresh:
            cookie = secrets.token_hex(32)
        request.state.viewer = hashlib.sha256(cookie.encode()).hexdigest()
        host = request.client.host if request.client else ""
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ip = None
        request.state.prefix = ".".join(str(ip).split(".")[:2]) if ip and ip.version == 4 else None
        if request.method in ("POST", "DELETE", "PUT"):
            now = time.monotonic()
            key = (hashlib.sha256(host.encode()).digest(), request.method)
            for old in [k for k, v in limits.items() if v[-1] <= now - 60]:
                del limits[old]
            times = limits.setdefault(key, deque())
            while times and times[0] <= now - 60:
                times.popleft()
            if len(times) >= (10 if request.method == "DELETE" else 30):
                return JSONResponse({"detail": "잠시 후 다시 시도해 주세요."}, status_code=429)
            times.append(now)
        response = await call_next(request)
        if fresh:
            response.set_cookie("dc_browser", cookie, max_age=31536000, httponly=True,
                                samesite="lax", secure=request.url.scheme == "https")
        return response

    @api.exception_handler(BoardError)
    async def board_error(request, exc):
        return JSONResponse({"detail": exc.message}, status_code=exc.status)

    @api.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({"detail": "필수 입력과 글자 수를 확인해 주세요."}, status_code=422)

    @api.get("/api/community")
    def community():
        return {"ai_configured": bool(os.getenv("HF_ENDPOINT_URL") and os.getenv("HF_TOKEN")),
                "personas": [{"id": key, "nickname": value["nickname"], "description": value.get("description", "")}
                             for key, value in prompt["personas"].items()]}

    @api.put("/api/posts/{post}/reactions/{kind}")
    def reaction(post: int, kind: Literal["like"], data: Reaction, request: Request):
        return store.react(post, request.state.viewer, kind, data.active)

    @api.get("/api/activity")
    def activity(request: Request):
        return store.activity(request.state.viewer)

    @api.get("/api/feed")
    def feed(request: Request,
             q: str = Query("", max_length=100),
             tag: list[Topic] = Query(default=[], max_length=5),
             category: Literal["assembly", "law", "election", "party", "free", ""] = "",
             view: Literal["all", "popular", "activity"] = "all",
             sort: Literal["latest", "comments", "popular", "active"] = "latest",
             page: int = Query(1, ge=1, le=100000),
             page_size: int = Query(20, ge=1, le=50)):
        return store.feed(request.state.viewer, q=q.strip(), category=category or None, tags=tag, view=view,
                          sort=sort, page=page, page_size=page_size)

    @api.get("/api/overview")
    def overview(request: Request):
        return store.overview(request.state.viewer)

    @api.get("/api/notifications")
    def notifications(request: Request):
        return store.notifications(request.state.viewer)

    @api.post("/api/notifications/read")
    def read_notifications(data: ReadNotifications, request: Request):
        store.read_notifications(request.state.viewer, data.last_id)
        return {"read": True}

    @api.post("/api/notifications/{entry}/read")
    def read_notification(entry: int, request: Request):
        store.read_notification(request.state.viewer, entry)
        return {"read": True}

    @api.get("/api/posts")
    def posts(request: Request):
        return store.listing(request.state.viewer)

    @api.get("/api/posts/{post}")
    def thread(post: int, request: Request):
        return store.detail(post, request.state.viewer)

    @api.post("/api/posts", status_code=201)
    def new_post(data: Post, request: Request):
        ident = store.create(title=data.title, name=data.name, body=data.body, password=data.password,
                             owner=request.state.viewer, prefix=request.state.prefix, category=data.category, tags=data.tags)
        wake.set()
        return {"id": ident}

    @api.post("/api/posts/{post}/comments", status_code=201)
    def new_comment(post: int, data: Comment, request: Request):
        ident = store.create(post=post, parent=data.parent, name=data.name, body=data.body,
                             password=data.password, owner=request.state.viewer, prefix=request.state.prefix)
        wake.set()
        return {"id": ident}

    @api.delete("/api/entries/{entry}")
    def delete(entry: int, data: Password):
        store.delete(entry, data.password)
        return {"deleted": True}

    @api.post("/api/entries/{entry}/retry")
    def retry(entry: int, request: Request):
        store.retry(entry, request.state.viewer)
        wake.set()
        return {"queued": True}

    @api.get("/")
    @api.get("/write")
    @api.get("/members")
    @api.get("/notifications")
    @api.get("/guide")
    @api.get("/posts/{post}")
    def page():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    api.mount("/static", StaticFiles(directory=STATIC), name="static")
    return api


app = create_app()
