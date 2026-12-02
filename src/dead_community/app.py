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

import yaml
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .board.store import Board, BoardError

STATIC = Path(__file__).with_name("static")


class Password(BaseModel):
    password: str = Field(min_length=1, max_length=128)


class Comment(Password):
    name: str = Field(min_length=1, max_length=40)
    body: str = Field(min_length=1, max_length=4000)
    parent: int | None = Field(default=None, gt=0)

    @field_validator("name", "body", mode="before")
    @classmethod
    def trim(cls, value):
        return value.strip() if isinstance(value, str) else value


class Post(Comment):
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

    def run():
        nonlocal model
        while not stop.is_set():
            job = store.next_job()
            if job is None:
                wake.wait(1)
                wake.clear()
                continue
            target, role, context = job
            try:
                if model is None:
                    from .rag.service import ReplyModel
                    model = ReplyModel(prompt)
                started = time.monotonic()
                answer, sources = model(role, context)
            except Exception:
                # No endpoint payloads, user text, or credentials in error logs.
                store.finish(target, role)
            else:
                store.finish(target, role, answer, sources, getattr(model, "model", None),
                             round((time.monotonic() - started) * 1000))

    @asynccontextmanager
    async def lifespan(app):
        nonlocal store
        store = Board(path or os.getenv("BOARD_DB") or "outputs/community/board.sqlite3", prompt["personas"])
        app.state.store = store
        stop.clear()
        thread = threading.Thread(target=run, daemon=True)
        if worker:
            thread.start()
        yield
        stop.set()
        wake.set()
        if worker:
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
        if request.method in ("POST", "DELETE"):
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

    @api.get("/api/posts")
    def posts(request: Request):
        return store.listing(request.state.viewer)

    @api.get("/api/posts/{post}")
    def thread(post: int, request: Request):
        return store.detail(post, request.state.viewer)

    @api.post("/api/posts", status_code=201)
    def new_post(data: Post, request: Request):
        ident = store.create(title=data.title, name=data.name, body=data.body, password=data.password,
                             owner=request.state.viewer, prefix=request.state.prefix)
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
    @api.get("/posts/{post}")
    def page():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    api.mount("/static", StaticFiles(directory=STATIC), name="static")
    return api


app = create_app()
