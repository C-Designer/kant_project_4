"""Vercel Queue subscriber for durable, per-persona board replies."""
import asyncio
from functools import lru_cache
from pathlib import Path

import yaml
from vercel.queue import Message, subscribe

from src.dead_community.replies.worker import process_reply


@lru_cache(maxsize=1)
def responder():
    from src.dead_community.rag.service import ReplyModel

    return ReplyModel(yaml.safe_load(Path("prompts/community.yaml").read_text()))


@subscribe(topic="community-replies", max_concurrency=2, retry_after=45)
async def generate_reply(message: Message):
    from src.dead_community.board.postgres import deployed_board

    def run():
        job = message.payload
        process_reply(deployed_board(), job["target"], job["role"], responder,
                      attempt=message.metadata.delivery_count)

    await asyncio.to_thread(run)
