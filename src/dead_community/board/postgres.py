"""PostgreSQL persistence for independently scaled Vercel functions."""
import asyncio
import re
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import psycopg

from ..personas.catalog import load_prompt
from ..settings import get_settings
from .store import Board, STATS


def board_row(cursor):
    """Provide the same named and positional column access as sqlite3.Row."""
    names = {col.name: idx for idx, col in enumerate(cursor.description or ())}

    class Row(tuple):
        def keys(self):
            return names.keys()

        def __getitem__(self, key):
            return super().__getitem__(names[key] if isinstance(key, str) else key)

    return Row


class PostgresQueries:
    def __init__(self, conn):
        self.conn = conn

    def execute(self, query, params=()):
        query = re.sub(r":([a-z_][a-z_0-9]*)", r"%(\1)s", query) if isinstance(params, dict) else query.replace("?", "%s")
        return self.conn.execute(query, params)

    def executemany(self, query, params):
        with self.conn.cursor() as cursor:
            cursor.executemany(query.replace("?", "%s"), params)


class PostgresBoard(Board):
    search_operator = "ILIKE"
    stats = STATS.replace("MAX(e.", "GREATEST(e.")
    tag_rows = "LATERAL (SELECT jsonb_array_elements_text(CAST(e.tags AS jsonb)) AS value)"
    wiki_source_rows = "LATERAL jsonb_array_elements(CAST(r.sources AS jsonb))"
    wiki_source_field = "s.value ->> '{name}'"
    wiki_context_separator = "STRPOS"
    latest_read = "GREATEST(notification_reads.last_id,excluded.last_id)"
    job_order = "persona"

    def __init__(self, url, personas, publisher=None):
        self.url = url
        self.personas = personas
        self.publisher = publisher or publish_jobs
        # Schema initialization must serialize concurrent cold starts.
        with self.db(True) as db:
            db.conn.execute(Path(__file__).parent.joinpath("schema", "postgres.sql").read_text(encoding="utf-8"))

    @contextmanager
    def db(self, write=False):
        with psycopg.connect(self.url, row_factory=board_row, prepare_threshold=None, connect_timeout=10) as conn:
            if write:
                conn.execute("SELECT pg_advisory_xact_lock(64922145)")
            yield PostgresQueries(conn)

    def publish(self, target, roles):
        # Publishers and consumers share the transaction lock. A delivery can
        # only read the job after commit. On rollback it finds no pending job.
        if roles:
            self.publisher(target, roles)


def publish_jobs(target, roles):
    from vercel.queue import send

    async def publish():
        await asyncio.gather(*(send("community-replies", {"target": target, "role": role}) for role in roles))

    asyncio.run(publish())


@lru_cache(maxsize=1)
def deployed_board():
    url = get_settings().board_database_url
    if not url:
        raise RuntimeError("Set DATABASE_URL for the deployed community board")
    return PostgresBoard(url, load_prompt()["personas"])
