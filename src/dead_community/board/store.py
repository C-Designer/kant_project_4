"""SQLite board storage. Each mutating operation runs in one transaction."""
import hashlib
import hmac
import json
import secrets
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from ..replies.selection import select_reply_personas


class BoardError(Exception):
    def __init__(self, status, message):
        self.status, self.message = status, message


def password_hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=16384, r=8, p=1)


class Board:
    def __init__(self, path, personas):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.personas = personas
        with self.db() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    post INTEGER REFERENCES entries(id) ON DELETE CASCADE,
                    parent INTEGER REFERENCES entries(id),
                    title TEXT, body TEXT NOT NULL, name TEXT, prefix TEXT, owner TEXT,
                    salt BLOB, digest BLOB, persona TEXT, sources TEXT DEFAULT '[]',
                    deleted INTEGER DEFAULT 0, created TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS thread ON entries(post,id);
                CREATE INDEX IF NOT EXISTS replies ON entries(parent);
                CREATE TABLE IF NOT EXISTS jobs (
                    target INTEGER REFERENCES entries(id) ON DELETE CASCADE,
                    persona TEXT, status TEXT NOT NULL DEFAULT 'pending',
                    PRIMARY KEY(target, persona)
                );
            """)

            columns = {r["name"] for r in db.execute("PRAGMA table_info(entries)")}
            for name, kind in (("model", "TEXT"), ("latency_ms", "INTEGER")):
                if name not in columns:
                    db.execute(f"ALTER TABLE entries ADD COLUMN {name} {kind}")

    @contextmanager
    def db(self, write=False):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()
        finally:
            db.close()

    @staticmethod
    def get(db, ident):
        row = db.execute("SELECT * FROM entries WHERE id=?", (ident,)).fetchone()
        if row is None:
            raise BoardError(404, "글을 찾을 수 없습니다.")
        return row

    def create(self, *, name, body, password, owner, prefix, title=None, post=None, parent=None):
        salt = secrets.token_bytes(16)
        digest = password_hash(password, salt)
        with self.db(True) as db:
            role, previous = None, []
            if post is not None:
                root = self.get(db, post)
                if root["post"] is not None:
                    raise BoardError(404, "게시글을 찾을 수 없습니다.")
                if parent is not None:
                    target = self.get(db, parent)
                    if target["post"] != post or target["deleted"]:
                        raise BoardError(409, "답할 수 없는 댓글입니다.")
                    role = target["persona"]
                    previous = [r[0] for r in db.execute(
                        "SELECT persona FROM entries WHERE parent=? AND persona IS NOT NULL", (parent,)
                    )]
            ident = db.execute("""
                INSERT INTO entries(post,parent,title,body,name,prefix,owner,salt,digest)
                VALUES(?,?,?,?,?,?,?,?,?)""",
                (post, parent, title, body, name, prefix, owner, salt, digest)).lastrowid
            roles = select_reply_personas(str(ident), self.personas, is_new_post=post is None,
                                         target_persona=role, existing_reply_personas=previous)
            db.executemany("INSERT INTO jobs(target,persona) VALUES(?,?)", [(ident, r) for r in roles])
            return ident

    def delete(self, ident, password):
        with self.db(True) as db:
            row = self.get(db, ident)
            if row["deleted"] or not row["salt"] or not hmac.compare_digest(
                password_hash(password, row["salt"]), row["digest"]
            ):
                raise BoardError(403, "삭제 비밀번호를 확인해 주세요.")
            if row["post"] is None:
                db.execute("DELETE FROM entries WHERE id=?", (ident,))
            else:
                db.execute("""UPDATE entries SET deleted=1, body='', name=NULL, prefix=NULL,
                           owner=NULL, salt=NULL, digest=NULL WHERE id=?""", (ident,))
                db.execute("DELETE FROM jobs WHERE target=?", (ident,))

    def public(self, row, viewer, root_owner):
        item = {k: row[k] for k in ("id", "parent", "created", "deleted")}
        if row["deleted"]:
            return dict(item, body="제거된 댓글입니다.")
        return dict(item, title=row["title"], body=row["body"], name=row["name"], prefix=row["prefix"],
                    mine=row["owner"] == viewer and bool(viewer),
                    op=bool(row["post"] and row["owner"] and row["owner"] == root_owner),
                    ai=bool(row["persona"]), sources=json.loads(row["sources"]),
                    model=row["model"], latency_ms=row["latency_ms"])

    def listing(self, viewer):
        with self.db() as db:
            return [self.public(r, viewer, None) for r in db.execute(
                "SELECT * FROM entries WHERE post IS NULL ORDER BY id DESC")]

    def detail(self, ident, viewer):
        with self.db() as db:
            root = self.get(db, ident)
            if root["post"] is not None:
                raise BoardError(404, "게시글을 찾을 수 없습니다.")
            comments = [self.public(r, viewer, root["owner"]) for r in db.execute(
                "SELECT * FROM entries WHERE post=? ORDER BY id", (ident,))]
            jobs = [dict(r) for r in db.execute("""SELECT target,status,count(*) AS count
                FROM jobs JOIN entries ON entries.id=target WHERE id=? OR post=?
                GROUP BY target,status""", (ident, ident))]
            return dict(post=self.public(root, viewer, None), comments=comments, jobs=jobs)

    def next_job(self):
        # Single worker: a pending job stays durable until its result commits.
        with self.db() as db:
            job = db.execute("""SELECT target,persona FROM jobs WHERE status='pending'
                              ORDER BY target, rowid LIMIT 1""").fetchone()
            if job is None:
                return None
            t = self.get(db, job["target"])
            root = self.get(db, t["post"]) if t["post"] else t
            parent = self.get(db, t["parent"]) if t["parent"] else None
            recent = db.execute("""SELECT body FROM entries WHERE post=? AND parent IS ?
                AND id<? AND deleted=0 ORDER BY id DESC LIMIT 6""",
                (t["post"], t["parent"], t["id"])).fetchall() if t["post"] else []
            ctx = dict(post=f"{root['title']}\n{root['body']}", target=t["body"],
                       parent=parent["body"] if parent and not parent["deleted"] else None,
                       recent=[r[0] for r in reversed(recent)])
            return job["target"], job["persona"], ctx

    def finish(self, target, role, answer=None, sources=(), model=None, latency_ms=None):
        with self.db(True) as db:
            status = "done" if answer else "failed"
            if not db.execute("""UPDATE jobs SET status=? WHERE target=? AND persona=?
                              AND status='pending'""", (status, target, role)).rowcount or not answer:
                return
            t = self.get(db, target)
            db.execute("""INSERT INTO entries(post,parent,body,name,persona,sources,model,latency_ms)
                VALUES(?,?,?,?,?,?,?,?)""", (t["post"] or target, target if t["post"] else None, answer,
                self.personas[role]["nickname"], role, json.dumps(sources, ensure_ascii=False), model, latency_ms))

    def retry(self, target, viewer):
        with self.db(True) as db:
            if self.get(db, target)["owner"] != viewer:
                raise BoardError(403, "작성한 브라우저에서 다시 시도해 주세요.")
            db.execute("UPDATE jobs SET status='pending' WHERE target=? AND status='failed'", (target,))
