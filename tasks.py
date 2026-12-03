"""Vercel Queue subscriber for durable, per-persona board replies."""
import asyncio
import time
from functools import lru_cache
from pathlib import Path

import httpx
import yaml
from vercel.queue import Message, subscribe

from src.dead_community.board.postgres import deployed_board


@lru_cache(maxsize=1)
def responder():
    from src.dead_community.rag.service import ReplyModel

    return ReplyModel(yaml.safe_load(Path("prompts/community.yaml").read_text()))


def process_reply(board, target, role, load_model=responder, attempt=1):
    job = board.next_job(target, role)
    if job is None:
        return
    started = time.monotonic()
    try:
        model = load_model()
        answer, sources = model(role, job[2])
    except (httpx.TransportError, httpx.HTTPStatusError) as exc:
        temporary = isinstance(exc, httpx.TransportError) or exc.response.status_code in {429, 502, 503, 504}
        if temporary and attempt < 5:
            raise RuntimeError("Model temporarily unavailable") from None
        board.finish(target, role)
        return
    except Exception:
        board.finish(target, role)
        return
    # An at-least-once redelivery can only commit one reply per pending job.
    board.finish(target, role, answer, sources, model.model, round((time.monotonic() - started) * 1000))


@subscribe(topic="community-replies", max_concurrency=2, retry_after=45)
async def generate_reply(message: Message[dict[str, object]]):
    def run():
        job = message.payload
        process_reply(deployed_board(), job["target"], job["role"], attempt=message.metadata.delivery_count)

    await asyncio.to_thread(run)
