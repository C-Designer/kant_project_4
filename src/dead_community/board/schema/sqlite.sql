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

-- 아래는 store.py가 ALTER TABLE 컬럼 보강을 마친 뒤에 실행한다. 아래 줄에서 파일을 둘로 나눈다.
-- @@after-alter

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
