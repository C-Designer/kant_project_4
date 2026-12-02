import threading
import time

from fastapi.testclient import TestClient

from src.dead_community.app import create_app

FORM = {"name": "감자", "password": "1234", "body": "본문"}
DELETE = {"password": "1234"}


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
