"""SQLite와 PostgreSQL 스키마 파일이 같은 entries 컬럼을 가진다."""
import re
from pathlib import Path

from src.dead_community.board import store

SCHEMA = Path("src/dead_community/board/schema")


def entries_columns(sql):
    """CREATE TABLE ... entries ( ... ); 안의 컬럼 이름을 순서대로 돌려준다."""
    sql = re.sub(r"--[^\n]*", "", sql)
    start = sql.index("CREATE TABLE IF NOT EXISTS entries (") + len("CREATE TABLE IF NOT EXISTS entries (")
    depth, items, current = 1, [], ""
    for char in sql[start:]:
        depth += (char == "(") - (char == ")")
        if depth == 0:
            break
        if char == "," and depth == 1:
            items.append(current)
            current = ""
        else:
            current += char
    items.append(current)
    names = [item.split()[0] for item in items]
    return [name for name in names if name.upper() not in ("PRIMARY", "FOREIGN", "UNIQUE", "CONSTRAINT")]


def test_entries_columns_match_between_sqlite_and_postgres():
    sqlite = entries_columns((SCHEMA / "sqlite.sql").read_text(encoding="utf-8"))
    # 예전 DB 호환용 ALTER TABLE로 더하는 컬럼은 store.ADDED_COLUMNS에 있다.
    sqlite += [name for name, _ in store.ADDED_COLUMNS]
    postgres = entries_columns((SCHEMA / "postgres.sql").read_text(encoding="utf-8"))
    assert len(sqlite) == len(set(sqlite))
    assert set(sqlite) == set(postgres), (sorted(set(sqlite) ^ set(postgres)))


def test_sqlite_schema_is_split_around_alter():
    assert "CREATE TABLE IF NOT EXISTS entries" in store.BASE_SCHEMA
    assert "feed_category" in store.INDEX_SCHEMA and "@@after-alter" not in store.INDEX_SCHEMA


def test_new_sqlite_db_has_all_indexes(tmp_path):
    import sqlite3

    store.Board(tmp_path / "board.db", {"p": {"nickname": "테스트"}})
    with sqlite3.connect(tmp_path / "board.db") as db:
        found = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
    expected = {"thread", "replies", "feed_posts", "feed_category", "owners", "thread_stats", "viewer_reactions", "item_read_entry"}
    assert expected <= found, sorted(expected - found)


def test_old_selection_path_reexports_same_function():
    from src.dead_community.personas import selection as new
    from src.dead_community.replies import selection as old

    assert old.select_reply_personas is new.select_reply_personas
