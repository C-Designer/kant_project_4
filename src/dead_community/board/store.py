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


CATEGORIES = ("assembly", "law", "election", "party", "free")
NOTIFICATION_LIMIT = 100
NOTIFICATION_EXCERPT = 200

# Per-post numbers shared by every listing-shaped response. Each subquery is
# answered from the thread_stats / reactions indexes without touching bodies.
STATS = """
    (SELECT COUNT(*) FROM entries c WHERE c.post=e.id AND c.deleted=0) AS comment_count,
    (SELECT COUNT(*) FROM entries c WHERE c.post=e.id AND c.deleted=0
        AND c.persona IS NOT NULL) AS ai_count,
    (SELECT COUNT(*) FROM entries c WHERE c.post=e.id AND c.deleted=0
        AND c.persona IS NULL) AS human_comment_count,
    (SELECT COUNT(*) FROM reactions r WHERE r.entry=e.id AND r.kind='like') AS likes,
    EXISTS(SELECT 1 FROM reactions r WHERE r.entry=e.id AND r.kind='like'
        AND r.viewer=:viewer) AS liked,
    MAX(e.created, COALESCE((SELECT MAX(c.created) FROM entries c
        WHERE c.post=e.id AND c.deleted=0), e.created)) AS last_activity,
    MAX(e.id, COALESCE((SELECT MAX(c.id) FROM entries c
        WHERE c.post=e.id AND c.deleted=0), e.id)) AS last_entry"""
STAT_KEYS = ("comment_count", "ai_count", "human_comment_count", "likes", "liked",
             "last_activity")
# Popular means people reacted: AI replies never qualify a post on their own.
POPULAR = "(likes>=2 OR human_comment_count>=2)"
SCORE = "(likes*2+human_comment_count)"
ORDERS = {
    "latest": "id DESC",
    "comments": "comment_count DESC, id DESC",
    "popular": f"{SCORE} DESC, id DESC",
    # last_entry breaks ties inside CURRENT_TIMESTAMP's one-second resolution.
    "active": "last_activity DESC, last_entry DESC, id DESC",
}
# Comments that notify :viewer: anything written on their post or in reply to
# their comment. Both halves start from the owner index.
NOTIFIES = """(
    SELECT c.id FROM entries c WHERE c.post IN
        (SELECT id FROM entries WHERE owner=:viewer AND post IS NULL)
    UNION
    SELECT c.id FROM entries c WHERE c.parent IN
        (SELECT id FROM entries WHERE owner=:viewer AND post IS NOT NULL))"""
NOT_MINE = "e.deleted=0 AND (e.owner IS NULL OR e.owner!=:viewer)"


def like_pattern(text):
    """Substring LIKE pattern in which %, _ and the escape itself are literal."""
    for char in "\\%_":
        text = text.replace(char, "\\" + char)
    return f"%{text}%"


class Board:
    search_operator = "LIKE"
    stats = STATS
    tag_rows = "json_each(e.tags)"
    latest_read = "MAX(last_id,excluded.last_id)"
    job_order = "rowid"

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
            for name, kind in (("model", "TEXT"), ("latency_ms", "INTEGER"), ("category", "TEXT DEFAULT 'free'"), ("tags", "TEXT")):
                if name not in columns:
                    db.execute(f"ALTER TABLE entries ADD COLUMN {name} {kind}")

            db.execute("UPDATE entries SET tags=json_array(category) WHERE tags IS NULL AND post IS NULL")

        with self.db(True) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS reactions (
                    entry INTEGER REFERENCES entries(id) ON DELETE CASCADE,
                    viewer TEXT NOT NULL, kind TEXT NOT NULL,
                    PRIMARY KEY(entry,viewer,kind)
                );
                CREATE TABLE IF NOT EXISTS notification_reads (
                    viewer TEXT PRIMARY KEY, last_id INTEGER NOT NULL DEFAULT 0
                );
                -- last_id above stays the "everything up to here" watermark;
                -- this table marks single notifications above it as read.
                CREATE TABLE IF NOT EXISTS notification_item_reads (
                    viewer TEXT NOT NULL,
                    entry INTEGER NOT NULL REFERENCES entries(id) ON DELETE CASCADE,
                    PRIMARY KEY(viewer,entry)
                ) WITHOUT ROWID;
                CREATE INDEX IF NOT EXISTS item_read_entry ON notification_item_reads(entry);
                CREATE INDEX IF NOT EXISTS feed_posts ON entries(id) WHERE post IS NULL;
                CREATE INDEX IF NOT EXISTS feed_category ON entries(category,id) WHERE post IS NULL;
                CREATE INDEX IF NOT EXISTS owners ON entries(owner,id);
                CREATE INDEX IF NOT EXISTS thread_stats ON entries(post,deleted,created,persona);
                CREATE INDEX IF NOT EXISTS viewer_reactions ON reactions(viewer,kind,entry);
            """)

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

    def create(self, *, name, body, password, owner, prefix, title=None, post=None, parent=None, category="free", tags=None):
        tags = list(dict.fromkeys(tags if tags is not None else [category]))
        category = tags[0] if tags else "free"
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
                INSERT INTO entries(post,parent,title,body,name,prefix,owner,salt,digest,category,tags)
                VALUES(?,?,?,?,?,?,?,?,?,?,?) RETURNING id""",
                (post, parent, title, body, name, prefix, owner, salt, digest, category, json.dumps(tags))).fetchone()[0]
            roles = select_reply_personas(str(ident), self.personas, is_new_post=post is None,
                                         target_persona=role, existing_reply_personas=previous)
            db.executemany("INSERT INTO jobs(target,persona) VALUES(?,?)", [(ident, r) for r in roles])
            self.publish(ident, roles)
            return ident

    def publish(self, target, roles):
        """The local worker reads pending jobs directly from SQLite."""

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
                    ai=bool(row["persona"]), persona=row["persona"], category=row["category"], tags=json.loads(row["tags"] or "[]"), sources=json.loads(row["sources"]),
                    model=row["model"], latency_ms=row["latency_ms"])

    def post_item(self, row, viewer):
        return dict(self.public(row, viewer, None), **{k: row[k] for k in STAT_KEYS})

    def enrich(self, db, ident, viewer):
        return self.post_item(db.execute(
            f"SELECT e.*, {self.stats} FROM entries e WHERE e.id=:id", dict(id=ident, viewer=viewer)
        ).fetchone(), viewer)

    def listing(self, viewer):
        with self.db() as db:
            return [self.post_item(r, viewer) for r in db.execute(
                f"SELECT e.*, {self.stats} FROM entries e WHERE e.post IS NULL ORDER BY e.id DESC",
                dict(viewer=viewer))]

    def feed(self, viewer, *, q="", category=None, tags=None, view="all", sort="latest", page=1, page_size=20):
        where, args = ["e.post IS NULL"], dict(viewer=viewer)
        selected = list(dict.fromkeys([*(tags or []), *([category] if category else [])]))
        if selected:
            placeholders = ",".join(f":tag_{index}" for index in range(len(selected)))
            where.append(f"EXISTS (SELECT 1 FROM {self.tag_rows} AS t WHERE value IN ({placeholders}))")
            args.update({f"tag_{index}": tag for index, tag in enumerate(selected)})
        if q:
            where.append(f"(e.title {self.search_operator} :q ESCAPE '\\' OR e.body {self.search_operator} :q ESCAPE '\\')")
            args["q"] = like_pattern(q)
        if view == "activity":
            where.append("e.owner=:viewer")
        posts = f"""WITH posts AS (SELECT e.*, {self.stats} FROM entries e WHERE {" AND ".join(where)})
            SELECT {{}} FROM posts""" + (f" WHERE {POPULAR}" if view == "popular" else "")
        with self.db() as db:
            total = db.execute(posts.format("COUNT(*)"), args).fetchone()[0]
            rows = db.execute(posts.format("*") + f" ORDER BY {ORDERS[sort]} LIMIT :limit OFFSET :offset",
                              dict(args, limit=page_size, offset=(page - 1) * page_size)).fetchall()
            return dict(items=[self.post_item(r, viewer) for r in rows], total=total,
                        page=page, page_size=page_size)

    def overview(self, viewer):
        args = dict(viewer=viewer)
        with self.db() as db:
            categories = dict.fromkeys(CATEGORIES, 0)
            for name, count in db.execute(
                    f"SELECT t.value, COUNT(*) FROM entries e, {self.tag_rows} t WHERE e.post IS NULL GROUP BY t.value"):
                if name in categories:
                    categories[name] = count
            total, mine = db.execute("""SELECT COUNT(*), COALESCE(SUM(CASE WHEN owner=:viewer THEN 1 ELSE 0 END), 0)
                FROM entries WHERE post IS NULL""", args).fetchone()
            hot = db.execute(f"""WITH posts AS (SELECT e.*, {self.stats} FROM entries e WHERE e.post IS NULL)
                SELECT * FROM posts WHERE {POPULAR} ORDER BY {ORDERS["popular"]} LIMIT 3""", args)
            return dict(total=total, mine=mine, categories=categories,
                        hot=[self.post_item(r, viewer) for r in hot],
                        unread_notifications=self.unread_count(db, viewer))

    def react(self, ident, viewer, kind, active):
        with self.db(True) as db:
            row = self.get(db, ident)
            if row["post"] is not None or row["deleted"]:
                raise BoardError(404, "게시글을 찾을 수 없습니다.")
            if active:
                db.execute("INSERT INTO reactions VALUES(?,?,?) ON CONFLICT DO NOTHING", (ident, viewer, kind))
            else:
                db.execute("DELETE FROM reactions WHERE entry=? AND viewer=? AND kind=?", (ident, viewer, kind))
            return self.enrich(db, ident, viewer)

    def activity(self, viewer):
        with self.db() as db:
            return [dict(id=r["id"], post=r["post"], body=r["body"], title=r["post_title"], created=r["created"])
                    for r in db.execute("""SELECT e.*, p.title AS post_title FROM entries e
                    JOIN entries p ON p.id=e.post WHERE e.owner=? AND e.deleted=0 ORDER BY e.id DESC""", (viewer,))]

    @staticmethod
    def watermark(db, viewer):
        read = db.execute("SELECT last_id FROM notification_reads WHERE viewer=?", (viewer,)).fetchone()
        return read[0] if read else 0

    def unread_count(self, db, viewer):
        return db.execute(f"""SELECT COUNT(*) FROM entries e WHERE e.id IN {NOTIFIES} AND {NOT_MINE}
            AND e.id>:last AND e.id NOT IN (SELECT entry FROM notification_item_reads
                WHERE viewer=:viewer)""", dict(viewer=viewer, last=self.watermark(db, viewer))).fetchone()[0]

    def notifications(self, viewer):
        """Newest NOTIFICATION_LIMIT notifications, bodies cut to an excerpt."""
        with self.db() as db:
            return [dict(id=r["id"], post=r["post"], title=r["post_title"], name=r["name"],
                         body=r["excerpt"], created=r["created"], kind=r["kind"], unread=bool(r["unread"]))
                    for r in db.execute(f"""SELECT e.id, e.post, e.name, e.created,
                        p.title AS post_title, substr(e.body,1,:excerpt) AS excerpt,
                        CASE WHEN t.owner=:viewer AND t.deleted=0 THEN 'reply' ELSE 'comment' END AS kind,
                        e.id>:last AND NOT EXISTS(SELECT 1 FROM notification_item_reads i
                            WHERE i.viewer=:viewer AND i.entry=e.id) AS unread
                    FROM entries e JOIN entries p ON p.id=e.post LEFT JOIN entries t ON t.id=e.parent
                    WHERE e.id IN {NOTIFIES} AND {NOT_MINE}
                    ORDER BY e.id DESC LIMIT :limit""",
                    dict(viewer=viewer, last=self.watermark(db, viewer),
                         excerpt=NOTIFICATION_EXCERPT, limit=NOTIFICATION_LIMIT))]

    def read_notification(self, viewer, ident):
        with self.db(True) as db:
            # Same 404 for "does not exist" and "belongs to someone else".
            if not db.execute(f"SELECT 1 FROM entries e WHERE e.id=:id AND e.id IN {NOTIFIES} AND {NOT_MINE}",
                              dict(viewer=viewer, id=ident)).fetchone():
                raise BoardError(404, "알림을 찾을 수 없습니다.")
            if ident > self.watermark(db, viewer):
                db.execute("INSERT INTO notification_item_reads VALUES(?,?) ON CONFLICT DO NOTHING", (viewer, ident))

    def read_notifications(self, viewer, last_id):
        with self.db(True) as db:
            # Clamp to a notification this viewer really has, so a future or
            # foreign id can never pre-read what has not arrived yet.
            last = db.execute(f"""SELECT MAX(e.id) FROM entries e WHERE e.id<=:last
                AND e.id IN {NOTIFIES} AND {NOT_MINE}""", dict(viewer=viewer, last=last_id)).fetchone()[0]
            if last is None:
                return
            db.execute(f"""INSERT INTO notification_reads VALUES(?,?) ON CONFLICT(viewer)
                DO UPDATE SET last_id={self.latest_read}""", (viewer, last))
            db.execute("""DELETE FROM notification_item_reads WHERE viewer=? AND entry<=
                (SELECT last_id FROM notification_reads WHERE viewer=?)""", (viewer, viewer))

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
            return dict(post=self.enrich(db, ident, viewer), comments=comments, jobs=jobs)

    def next_job(self, target=None, role=None):
        # Single worker: a pending job stays durable until its result commits.
        with self.db(target is not None) as db:
            condition = " AND target=? AND persona=?" if target is not None else ""
            args = (target, role) if target is not None else ()
            job = db.execute(f"""SELECT target,persona FROM jobs WHERE status='pending'{condition}
                              ORDER BY target, {self.job_order} LIMIT 1""", args).fetchone()
            if job is None:
                return None
            t = self.get(db, job["target"])
            root = self.get(db, t["post"]) if t["post"] else t
            parent = self.get(db, t["parent"]) if t["parent"] else None
            recent = db.execute("""SELECT body FROM entries WHERE post=? AND parent IS NOT DISTINCT FROM ?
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
            jobs = db.execute("UPDATE jobs SET status='pending' WHERE target=? AND status='failed' RETURNING persona", (target,)).fetchall()
            self.publish(target, [r[0] for r in jobs])
