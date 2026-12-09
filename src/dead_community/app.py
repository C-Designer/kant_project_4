"""Local single-worker community application."""
import threading
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from .api import STATIC
from .api.errors import add_error_handlers
from .api.middleware import add_identity
from .api.routes import add_routes
from .board.store import Board
from .personas.catalog import load_prompt
from .replies import worker as reply_worker
from .settings import get_settings


def create_app(path=None, responder=None, worker=True):
    load_dotenv()
    prompt = load_prompt()
    store = None
    stop, wake = threading.Event(), threading.Event()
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
        settings = get_settings()
        remote = path is None and bool(settings.vercel or settings.board_database_url)
        if remote:
            from .board.postgres import deployed_board
            store = deployed_board()
        else:
            store = Board(path or settings.board_db or "outputs/community/board.sqlite3", prompt["personas"])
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

    api.state.prompt = prompt
    api.state.wake = wake
    add_identity(api)
    add_error_handlers(api)
    add_routes(api)

    api.mount("/static", StaticFiles(directory=STATIC), name="static")
    return api


app = create_app()
