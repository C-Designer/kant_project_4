import threading
import time

from fastapi.testclient import TestClient

from src.dead_community.app import create_app
from src.dead_community.corpus.loading import DATA, read_rows

FORM = {"name": "감자", "password": "1234", "body": "본문"}
DELETE = {"password": "1234"}


def test_wiki_shows_only_cited_excerpt_from_its_thread(tmp_path):
    app = create_app(tmp_path / "board.db", worker=False)
    with TestClient(app) as client:
        post = client.post("/api/posts", json=dict(FORM, title="절차 질문")).json()["id"]
        store = app.state.store
        _, role, _ = store.next_job()
        store.finish(post, role, "[절차 안내](ref:S1) 참고해 봐요.", sources=[
            {"id": "S1", "title": "절차 안내", "text": "발췌 내용", "cited": True},
            {"id": "S2", "title": "추가 자료", "text": "인용 안 된 내용", "cited": False},
        ])
        reply = client.get(f"/api/posts/{post}").json()["comments"][0]["id"]
        wiki = f"/wiki/{post}/{reply}/S1"
        page = client.get(wiki)
        assert page.is_success
        assert "/static/wiki.css" in page.text and "/static/wiki.js" in page.text
        assert "/static/board.js" not in page.text
        assert client.get("/api" + wiki).json() == {
            "title": "절차 안내", "text": "발췌 내용", "thread_title": "절차 질문", "category": "free",
        }
        assert client.get(f"/api/wiki/{post}/{reply}/S2").status_code == 404
        assert client.get(f"/api/wiki/{post + 99}/{reply}/S1").status_code == 404
        alias = f"/wiki/cite/{post}/{role}/S1"
        assert client.get(alias, follow_redirects=False).headers["location"] == wiki
        assert client.get(f"/wiki/cite/{post}/{role}/S2").status_code == 404
        assert client.request("DELETE", f"/api/entries/{post}", json=DELETE).is_success
        assert client.get("/api" + wiki).status_code == 404
        assert client.get(alias).status_code == 404


def test_wiki_catalog_searches_and_groups_public_cited_excerpts(tmp_path):
    app = create_app(tmp_path / "board.db", worker=False)
    with TestClient(app) as client:
        def cite(title, text, category, context_id, *, cited=True):
            post = client.post("/api/posts", json=dict(FORM, title="질문", category=category)).json()["id"]
            with app.state.store.db() as db:
                role = db.execute("SELECT persona FROM jobs WHERE target=?", (post,)).fetchone()[0]
            app.state.store.finish(post, role, "답글", sources=[
                {"id": "S1", "title": title, "text": text, "cited": cited, "context_id": context_id},
            ])
            return post

        earlier = cite("가결 절차", "국회의 법안 처리 절차", "assembly", "a" * 64 + ":first")
        newest = cite("가결 절차", "위원회에서 법안을 심사한다", "assembly", "a" * 64 + ":second")
        cite("선거 안내", "득표율 50% 기준", "election", "election")
        cite("미인용 자료", "검색되면 안 되는 자료", "election", "unused", cited=False)
        deleted = cite("삭제 자료", "검색되면 안 되는 자료", "free", "deleted")
        assert client.request("DELETE", f"/api/entries/{deleted}", json=DELETE).is_success

        home = client.get("/wiki")
        assert home.is_success and "자료 찾아보기" in home.text
        catalog = client.get("/api/wiki").json()
        assert catalog["total"] == 2
        assert [item["title"] for item in catalog["items"]] == ["선거 안내", "가결 절차"]
        assert catalog["items"][1]["post"] == newest
        filtered = client.get("/api/wiki", params={"category": "assembly", "q": "위원회"}).json()
        assert [item["title"] for item in filtered["items"]] == ["가결 절차"]
        matching_excerpt = client.get("/api/wiki", params={"q": "국회의 법안 처리"}).json()
        assert matching_excerpt["items"][0]["post"] == earlier
        assert client.get("/api/wiki", params={"q": "%"}).json()["total"] == 1
        assert client.get("/api/wiki", params={"q": "검색되면 안 되는"}).json()["total"] == 0
        second_page = client.get("/api/wiki", params={"sort": "title", "page": 2, "page_size": 1}).json()
        assert second_page["total"] == 2 and len(second_page["items"]) == 1


def test_wiki_corpus_search_and_original_keep_citation_excerpt_separate(tmp_path):
    rows = read_rows(DATA / "corpus.jsonl")
    first = rows[0]
    doc_id = first["doc_id"]
    original_path = f"/wiki/doc/{doc_id}"
    expected = [row["context"] for row in rows if row["doc_id"] == doc_id]
    app = create_app(tmp_path / "board.db", worker=False)
    with TestClient(app) as client:
        catalog = client.get("/api/wiki", params={"scope": "corpus", "page_size": 1}).json()
        assert catalog["total"] == len({row["doc_id"] for row in rows})
        assert client.get("/api/wiki").json()["total"] == 0
        search = client.get("/api/wiki", params={"scope": "corpus", "q": first["doc_title"]}).json()
        assert search["items"][0]["doc_id"] == doc_id
        topic = search["items"][0]["topics"][0]
        filtered = client.get("/api/wiki", params={"scope": "corpus", "category": topic}).json()
        assert 0 < filtered["total"] < catalog["total"]
        assert all(topic in item["topics"] for item in filtered["items"])
        assert client.get(original_path).is_success
        original = client.get("/api" + original_path).json()
        assert original["title"] == first["doc_title"] and original["passages"] == expected
        assert original["topics"] == search["items"][0]["topics"]
        assert client.get("/api/wiki/doc/unknown").status_code == 404

        post = client.post("/api/posts", json=dict(FORM, title="절차 질문")).json()["id"]
        store = app.state.store
        _, role, _ = store.next_job()
        excerpt = first["context"][:60]
        store.finish(post, role, "[자료](ref:S1)", sources=[{
            "id": "S1", "title": first["doc_title"], "text": excerpt,
            "cited": True, "context_id": first["context_id"],
        }])
        reply = client.get(f"/api/posts/{post}").json()["comments"][0]["id"]
        citation_path = f"/wiki/{post}/{reply}/S1"
        assert client.get(citation_path).is_success
        citation = client.get("/api" + citation_path).json()
        assert citation["text"] == excerpt and citation["doc_id"] == doc_id
        assert "passages" not in citation


def test_identity_deletion_and_inflight_job(tmp_path):
    api = create_app(tmp_path / "board.db", worker=False)
    with TestClient(api, client=("118.235.1.2", 123)) as user:
        post = user.post("/api/posts", json=dict(FORM, title="절차 질문")).json()["id"]
        path = f"/api/posts/{post}"
        comment = user.post(path + "/comments", json=FORM).json()["id"]
        reply = user.post(path + "/comments", json=dict(FORM, parent=comment)).json()["id"]
        info = user.get(path).json()
        assert info["post"]["mine"] and info["post"]["prefix"] == "118.235"
        assert info["comments"][0]["op"] and info["comments"][0]["mine"]
        assert user.patch(path, json=FORM).status_code == 405
        assert user.post(path + "/comments", json=dict(FORM, name="  ")).status_code == 422
        other = user.post("/api/posts", json=dict(FORM, title="다른 글")).json()["id"]
        assert user.post(f"/api/posts/{other}/comments", json=dict(FORM, parent=comment)).status_code == 409
        store = api.state.store
        with store.db() as db:
            role = db.execute("SELECT persona FROM jobs WHERE target=?", (comment,)).fetchone()[0]
        user.cookies.clear()
        assert not user.get(path).json()["post"]["mine"]
        assert user.request("DELETE", f"/api/entries/{comment}", json={"password": "틀림"}).status_code == 403
        assert user.request("DELETE", f"/api/entries/{comment}", json=DELETE).is_success
        store.finish(comment, role, "삭제 후 도착")
        left = user.get(path).json()["comments"]
        assert len(left) == 2 and left[1]["id"] == reply
        assert left[0]["body"] == "제거된 댓글입니다." and "name" not in left[0]
        assert user.request("DELETE", f"/api/entries/{post}", json=DELETE).is_success
        assert user.get(path).status_code == 404
        assert {p["id"] for p in user.get("/api/posts").json()} == {other}


def test_durable_jobs_retry_and_persona_branch(tmp_path):
    db = tmp_path / "board.db"
    with TestClient(create_app(db, worker=False), client=("2001:db8::1", 1)) as client:
        first = client.post("/api/posts", json=dict(FORM, title="게시글")).json()["id"]
        path = f"/api/posts/{first}"
        before = client.get(path).json()
        assert before["post"]["prefix"] is None
        expected = before["jobs"][0]["count"]
        cookies = dict(client.cookies)
    first_call = threading.Event()

    def respond(role, context):
        if not first_call.is_set():
            first_call.set()
            raise RuntimeError("test endpoint unavailable")
        return "테스트 답변", []

    def settled(client):
        for _ in range(150):
            info = client.get(path).json()
            if all(j["status"] != "pending" for j in info["jobs"]):
                return info
            time.sleep(0.03)
        raise AssertionError("worker did not finish")

    with TestClient(create_app(db, responder=respond)) as client:
        client.cookies.update(cookies)
        info = settled(client)
        assert len(info["comments"]) == expected - 1
        assert client.post(f"/api/entries/{first}/retry").is_success
        info = settled(client)
        assert len(info["comments"]) == expected
        ai = info["comments"][0]
        target = client.post(path + "/comments", json=dict(FORM, parent=ai["id"])).json()["id"]
        answers = [r for r in settled(client)["comments"] if r["parent"] == target]
        assert [r["name"] for r in answers] == [ai["name"]]


def test_community_features_are_scoped_and_survive_restart(tmp_path):
    db = tmp_path / 'community.db'
    app = create_app(db, worker=False)
    with TestClient(app) as owner, TestClient(create_app(db, worker=False)) as visitor:
        personas = owner.get('/api/community').json()['personas']
        assert len({p['nickname'] for p in personas}) == len(personas) == 8
        assert all(set(p) == {'id', 'nickname', 'description'} for p in personas)
        post = owner.post('/api/posts', json=dict(FORM, title='입법 과정', category='law')).json()['id']
        path = f'/api/posts/{post}'
        assert owner.post('/api/posts', json=dict(FORM, title='bad', category='invalid')).status_code == 422
        for _ in range(2):
            assert visitor.put(path+'/reactions/like', json={'active': True}).json()['likes'] == 1
        assert visitor.put(path+'/reactions/bookmark', json={'active': True}).status_code == 422
        own = owner.get('/api/posts').json()[0]
        other = visitor.get('/api/posts').json()[0]
        assert own['category'] == 'law' and own['likes'] == 1
        assert not own['liked']
        assert other['liked'] and not other['mine']
        comment = visitor.post(path+'/comments', json=FORM).json()['id']
        assert visitor.get('/api/activity').json()[0]['id'] == comment
        assert owner.get('/api/activity').json() == []
        alerts = owner.get('/api/notifications').json()
        assert len(alerts) == 1 and alerts[0]['unread']
        assert visitor.get('/api/notifications').json() == []
        owner.post('/api/notifications/read', json={'last_id': comment})
        assert not owner.get('/api/notifications').json()[0]['unread']
        reply = owner.post(path+'/comments', json=dict(FORM, parent=comment)).json()['id']
        assert visitor.get('/api/notifications').json()[0]['id'] == reply
        role = app.state.store.next_job()[1]
        app.state.store.finish(post, role, '근거를 확인한 AI 답변')
        listing = owner.get('/api/posts').json()[0]
        assert listing['comment_count'] == 3 and listing['ai_count'] == 1
        assert owner.get('/api/notifications').json()[0]['unread']
        cookies = dict(visitor.cookies)
    with TestClient(create_app(db, worker=False)) as visitor:
        visitor.cookies.update(cookies)
        assert visitor.get('/api/posts').json()[0]['liked']
        assert visitor.put(path+'/reactions/like', json={'active': False}).json()['likes'] == 0
        visitor.request('DELETE', f'/api/entries/{post}', json=DELETE)
        assert visitor.get('/api/notifications').json() == []
        assert visitor.get('/api/posts').json() == []
        assert visitor.put(path+'/reactions/like', json={'active': True}).status_code == 404


def clients(db, count):
    """One app per browser, each on its own host so rate limits stay separate."""
    return [TestClient(create_app(db, worker=False), client=(f"10.0.0.{n + 1}", 1)) for n in range(count)]


def ai_comment(app, post, parent=None):
    with app.state.store.db(True) as db:
        return db.execute("INSERT INTO entries(post,parent,body,name,persona) VALUES(?,?,?,?,?)",
                          (post, parent, "AI 답변", "AI", "moderate")).lastrowid


def feed_ids(client, **params):
    data = client.get("/api/feed", params=params)
    assert data.status_code == 200, data.text
    return [p["id"] for p in data.json()["items"]]


def test_feed_filters_search_paging_and_sorting(tmp_path):
    owner, visitor, third = clients(tmp_path / "feed.db", 3)
    with owner, visitor, third:
        def write(title, body, category):
            return owner.post("/api/posts", json=dict(FORM, title=title, body=body, category=category)).json()["id"]

        p1 = write("100% 확실한 질문", "본문", "law")
        p2 = write("100점 만점", "a_b 표기", "free")
        p3 = write("선거 axb", "경로 c:\\dir", "election")

        # LIKE wildcards and the escape character are ordinary characters.
        assert feed_ids(owner, q="100") == [p2, p1]
        assert feed_ids(owner, q="100%") == [p1]
        assert feed_ids(owner, q="%") == [p1]
        assert feed_ids(owner, q="a_b") == [p2]
        assert feed_ids(owner, q="_") == [p2]
        assert feed_ids(owner, q="\\") == [p3]
        assert feed_ids(owner, q="AXB") == [p3]
        assert feed_ids(owner, q="  표기  ") == [p2]
        assert feed_ids(owner, q="없는 말") == []

        assert feed_ids(owner, category="law") == [p1]
        assert feed_ids(owner, category="") == [p3, p2, p1]
        assert feed_ids(owner, category="law", q="100") == [p1]
        assert feed_ids(owner, category="party") == []
        for bad in ({"category": "bad"}, {"view": "bad"}, {"sort": "bad"}, {"page": 0},
                    {"page_size": 0}, {"page_size": 51}, {"q": "가" * 101}):
            assert owner.get("/api/feed", params=bad).status_code == 422

        first = owner.get("/api/feed", params={"page_size": 2}).json()
        assert [p["id"] for p in first["items"]] == [p3, p2]
        assert (first["total"], first["page"], first["page_size"]) == (3, 1, 2)
        assert feed_ids(owner, page_size=2, page=2) == [p1]
        last = owner.get("/api/feed", params={"page_size": 2, "page": 3}).json()
        assert last["items"] == [] and last["total"] == 3
        assert owner.get("/api/feed").json()["page_size"] == 20

        # Viewer-scoped views.
        assert visitor.get("/api/feed", params={"view": "bookmarks"}).status_code == 422
        assert feed_ids(owner, view="activity") == [p3, p2, p1]
        assert feed_ids(visitor, view="activity") == []
        assert feed_ids(owner, view="activity", category="free") == [p2]

        # p2: three AI replies and one like. p1: two human comments. p3: two likes.
        for _ in range(3):
            ai_comment(owner.app, p2)
        visitor.put(f"/api/posts/{p2}/reactions/like", json={"active": True})
        human = [visitor.post(f"/api/posts/{p1}/comments", json=FORM).json()["id"] for _ in range(2)]
        for user in (visitor, third, third):
            user.put(f"/api/posts/{p3}/reactions/like", json={"active": True})

        items = {p["id"]: p for p in owner.get("/api/feed").json()["items"]}
        assert (items[p2]["comment_count"], items[p2]["ai_count"], items[p2]["human_comment_count"]) == (3, 3, 0)
        assert (items[p1]["comment_count"], items[p1]["human_comment_count"]) == (2, 2)
        assert items[p3]["likes"] == 2 and not items[p3]["liked"] and items[p3]["mine"]
        legacy = owner.get("/api/posts").json()
        assert [p["id"] for p in legacy] == [p3, p2, p1]
        assert set(legacy[0]) == set(items[p3]) and legacy[1]["human_comment_count"] == 0
        assert owner.get(f"/api/posts/{p1}").json()["post"]["human_comment_count"] == 2

        assert feed_ids(owner, sort="comments") == [p2, p1, p3]
        assert feed_ids(owner, sort="popular") == [p3, p2, p1]  # scores 4, 2, 2; ties by newest id
        assert feed_ids(owner, sort="active") == [p1, p2, p3]
        assert feed_ids(owner, view="popular") == [p3, p1]  # AI-only p2 never qualifies
        assert feed_ids(owner, view="popular", sort="popular", category="law") == [p1]
        assert owner.get("/api/feed", params={"view": "popular"}).json()["total"] == 2

        seen = visitor.get("/api/overview").json()
        assert (seen["total"], seen["mine"]) == (3, 0)
        assert seen["categories"] == {"assembly": 0, "law": 1, "election": 1, "party": 0, "free": 1}
        assert [p["id"] for p in seen["hot"]] == [p3, p1] and seen["hot"][0]["liked"]
        mine = owner.get("/api/overview").json()
        assert (mine["mine"], mine["unread_notifications"]) == (3, 5)  # 3 AI + 2 human

        # A removed human comment stops counting; a new one makes the post active.
        assert visitor.request("DELETE", f"/api/entries/{human[0]}", json=DELETE).is_success
        assert feed_ids(owner, view="popular") == [p3]
        third.post(f"/api/posts/{p3}/comments", json=FORM)
        assert feed_ids(owner, sort="active") == [p3, p1, p2]
        assert [p["id"] for p in owner.get("/api/overview").json()["hot"]] == [p3]


def test_notifications_read_individually_and_within_bounds(tmp_path):
    db = tmp_path / "alerts.db"
    owner, visitor, third = clients(db, 3)
    with owner, visitor, third:
        post = owner.post("/api/posts", json=dict(FORM, title="알림 글")).json()["id"]
        path = f"/api/posts/{post}/comments"

        def alerts(client):
            return {a["id"]: (a["kind"], a["unread"]) for a in client.get("/api/notifications").json()}

        def read(client, ident):
            return client.post(f"/api/notifications/{ident}/read")

        # Reading everything before anything arrived must not pre-read the future.
        assert owner.post("/api/notifications/read", json={"last_id": 10**9}).json() == {"read": True}
        c1 = visitor.post(path, json=dict(FORM, body="가" * 500)).json()["id"]
        r1 = owner.post(path, json=dict(FORM, parent=c1)).json()["id"]
        c2 = visitor.post(path, json=FORM).json()["id"]
        c3 = third.post(path, json=dict(FORM, parent=c1)).json()["id"]
        own = owner.post(path, json=FORM).json()["id"]
        c4 = visitor.post(path, json=dict(FORM, parent=own)).json()["id"]
        ai = ai_comment(owner.app, post, c2)

        # kind follows the real reply target, not merely "has a parent".
        assert alerts(owner) == {ai: ("comment", True), c4: ("reply", True), c3: ("comment", True),
                                 c2: ("comment", True), c1: ("comment", True)}
        assert alerts(visitor) == {ai: ("reply", True), c3: ("reply", True), r1: ("reply", True)}
        assert alerts(third) == {}
        rows = owner.get("/api/notifications").json()
        assert [a["id"] for a in rows] == [ai, c4, c3, c2, c1]
        assert rows[-1]["body"] == "가" * 200 and rows[-1]["post"] == post and rows[-1]["title"] == "알림 글"

        # One notification is read on its own: older ones stay unread.
        assert read(owner, c3).json() == {"read": True}
        assert read(owner, c3).status_code == 200
        assert {k for k, v in alerts(owner).items() if v[1]} == {ai, c4, c2, c1}
        assert owner.get("/api/overview").json()["unread_notifications"] == 4
        assert alerts(visitor)[c3] == ("reply", True)

        # Other people's notifications, own comments and unknown ids are refused.
        for client, ident in ((visitor, c2), (third, c1), (third, r1), (owner, r1), (owner, own),
                              (owner, post), (owner, 10**9)):
            assert read(client, ident).status_code == 404
        assert {k for k, v in alerts(owner).items() if v[1]} == {ai, c4, c2, c1}
        assert alerts(visitor)[r1] == ("reply", True)

        # Read-all keeps its watermark meaning and stops exactly at last_id.
        owner.post("/api/notifications/read", json={"last_id": c2})
        assert {k for k, v in alerts(owner).items() if v[1]} == {ai, c4}
        owner.post("/api/notifications/read", json={"last_id": c1})  # never moves backwards
        assert {k for k, v in alerts(owner).items() if v[1]} == {ai, c4}
        assert owner.post("/api/notifications/read", json={"last_id": -1}).status_code == 422

        # A foreign or future last_id is clamped to the caller's own newest notification.
        visitor.post("/api/notifications/read", json={"last_id": c4})
        third.post("/api/notifications/read", json={"last_id": 10**9})
        owner.post("/api/notifications/read", json={"last_id": 10**9})
        assert not any(unread for _, unread in alerts(owner).values())
        assert {k for k, v in alerts(visitor).items() if v[1]} == {ai}
        r2 = owner.post(path, json=dict(FORM, parent=c3)).json()["id"]
        c5 = visitor.post(path, json=FORM).json()["id"]
        assert alerts(third) == {r2: ("reply", True)}
        assert alerts(owner)[c5] == ("comment", True)
        assert {k for k, v in alerts(owner).items() if v[1]} == {c5}

        # Deleted comments disappear from notifications together with their read marks.
        assert read(visitor, ai).status_code == 200
        assert visitor.request("DELETE", f"/api/entries/{c5}", json=DELETE).is_success
        assert c5 not in alerts(owner) and read(owner, c5).status_code == 404
        cookies = dict(visitor.cookies)

    with TestClient(create_app(db, worker=False)) as visitor:
        visitor.cookies.update(cookies)
        assert {k: v[1] for k, v in alerts(visitor).items()} == {ai: False, c3: False, r1: False}


def test_notifications_are_capped_and_old_databases_migrate(tmp_path):
    import sqlite3

    db = tmp_path / "old.db"
    with TestClient(create_app(db, worker=False)) as owner:
        post = owner.post("/api/posts", json=dict(FORM, title="오래된 글")).json()["id"]
        first = ai_comment(owner.app, post)
        cookies = dict(owner.cookies)
    # Back to the schema that only knew the watermark table.
    with sqlite3.connect(db) as old:
        old.executescript("""DROP TABLE notification_item_reads; DROP INDEX feed_posts;
            DROP INDEX feed_category; DROP INDEX owners; DROP INDEX thread_stats;
            DROP INDEX viewer_reactions;""")
        viewer = old.execute("SELECT owner FROM entries WHERE id=?", (post,)).fetchone()[0]
        old.execute("INSERT INTO notification_reads VALUES(?,?)", (viewer, first))
    with TestClient(create_app(db, worker=False)) as owner:
        owner.cookies.update(cookies)
        ids = [ai_comment(owner.app, post) for _ in range(104)]
        rows = owner.get("/api/notifications").json()
        assert [a["id"] for a in rows] == ids[::-1][:100] and all(a["unread"] for a in rows)
        assert owner.get("/api/overview").json()["unread_notifications"] == 104
        assert owner.post(f"/api/notifications/{first}/read").json() == {"read": True}
        assert owner.post(f"/api/notifications/{ids[-1]}/read").json() == {"read": True}
        assert owner.get("/api/overview").json()["unread_notifications"] == 103
        owner.post("/api/notifications/read", json={"last_id": ids[-1]})
        assert owner.get("/api/overview").json()["unread_notifications"] == 0
        with owner.app.state.store.db() as check:
            assert check.execute("SELECT COUNT(*) FROM notification_item_reads").fetchone()[0] == 0
            assert check.execute("SELECT last_id FROM notification_reads").fetchone()[0] == ids[-1]


def test_author_fields_are_required_for_posts_and_comments(tmp_path):
    with TestClient(create_app(tmp_path / "required.db", worker=False)) as client:
        valid = dict(FORM, password=" keep spaces ", title="필수 입력 확인")
        post = client.post("/api/posts", json=valid).json()["id"]
        for path in ("/api/posts", f"/api/posts/{post}/comments"):
            for field in ("name", "password"):
                for value in (None, "", "   "):
                    data = dict(valid)
                    if value is None:
                        del data[field]
                    else:
                        data[field] = value
                    assert client.post(path, json=data).status_code == 422
        # Leading/trailing spaces in a nonblank password are significant.
        assert client.request("DELETE", f"/api/entries/{post}", json={"password": "keep spaces"}).status_code == 403
        assert client.request("DELETE", f"/api/entries/{post}", json={"password": valid["password"]}).is_success


def test_multiple_tags_persist_filter_and_count_once(tmp_path):
    db = tmp_path / "tags.db"
    with TestClient(create_app(db, worker=False)) as client:
        post = client.post("/api/posts", json=dict(FORM, title="여러 주제", tags=["assembly", "law", "law"])).json()["id"]
        untagged = client.post("/api/posts", json=dict(FORM, title="태그 없음", tags=[])).json()["id"]
        assert client.post("/api/posts", json=dict(FORM, title="잘못된 태그", tags=["unknown"])).status_code == 422
        for category in ("assembly", "law"):
            feed = client.get("/api/feed", params={"category": category}).json()
            assert [p["id"] for p in feed["items"]] == [post]
        counts = client.get("/api/overview").json()["categories"]
        assert counts["assembly"] == counts["law"] == 1
        assert counts["free"] == 0
        # Simulate a pre-migration row, retaining its legacy single category.
        with client.app.state.store.db(True) as conn:
            conn.execute("UPDATE entries SET tags=NULL, category='election' WHERE id=?", (untagged,))
    with TestClient(create_app(db, worker=False)) as client:
        assert client.get(f"/api/posts/{post}").json()["post"]["tags"] == ["assembly", "law"]
        assert client.get(f"/api/posts/{untagged}").json()["post"]["tags"] == ["election"]
        assert client.get("/api/feed?category=election").json()["total"] == 1


def test_feed_multi_tag_union_and_validation(tmp_path):
    with TestClient(create_app(tmp_path / "filter.db", worker=False)) as client:
        def post(title, tags):
            return client.post('/api/posts', json=dict(FORM, title=title, tags=tags)).json()['id']
        both = post('두 태그', ['law', 'assembly'])
        law = post('입법만', ['law'])
        assembly = post('국회만', ['assembly'])
        post('다른 주제', ['election'])
        post('태그 없음', [])
        result = client.get('/api/feed', params=[('tag', 'law'), ('tag', 'assembly')]).json()
        assert result['total'] == 3
        assert [p['id'] for p in result['items']] == [assembly, law, both]
        assert client.get('/api/feed?tag=law').json()['total'] == 2
        assert client.get('/api/feed?tag=party&tag=law').json()['total'] == 2
        assert client.get('/api/feed?tag=party').json()['total'] == 0
        assert client.get('/api/feed?tag=unknown').status_code == 422
        assert client.get('/api/feed?category=law&tag=assembly').json()['total'] == 3
        assert client.get('/api/feed?tag=law&tag=law').json()['total'] == 2
        assert client.get('/api/feed?tag=law&tag=assembly&q=입법만').json()['total'] == 1
        page = client.get('/api/feed?tag=law&tag=assembly&page_size=2&page=2').json()
        assert page['total'] == 3 and [p['id'] for p in page['items']] == [both]
        assert client.get('/api/feed').json()['total'] == 5
