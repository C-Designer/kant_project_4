import logging
import os
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from src.dead_community import app
from src.dead_community.board.store import Board
from src.dead_community.replies import worker


@pytest.fixture
def board(tmp_path):
    return Board(tmp_path / "board.db", {"p": {"nickname": "테스트"}})


@pytest.fixture
def backoffs(monkeypatch):
    attempts = []

    def retry_delay(attempt):
        attempts.append(attempt)
        return 0.0

    monkeypatch.setattr(worker, "retry_delay", retry_delay)
    return attempts


def create_post(board, body="법안"):
    return board.create(title="질문", body=body, owner="tester", password="pw",
                        prefix=None, name="guest")


def run_local_reply(board, monkeypatch, responder):
    monkeypatch.setattr(app, "Board", lambda path, personas: board)
    with TestClient(app.create_app(board.path, responder=responder)) as client:
        response = client.post("/api/posts", json={
            "title": "질문", "body": "법안", "password": "pw", "name": "guest",
        })
        assert response.status_code == 201
        target = response.json()["id"]
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            info = client.get(f"/api/posts/{target}").json()
            if info["jobs"][0]["status"] != "pending":
                return info
            time.sleep(0.01)
        pytest.fail("Local reply job stayed pending")


def test_local_worker_retries_then_stores_one_reply(board, monkeypatch, backoffs):
    calls = []

    def respond(role, context):
        calls.append((role, context["target"]))
        if len(calls) == 1:
            raise httpx.ConnectTimeout("warming")
        return "답변", []

    respond.model = "fixture"
    info = run_local_reply(board, monkeypatch, respond)

    assert calls == [("p", "법안"), ("p", "법안")]
    assert backoffs == [1]
    assert info["jobs"][0]["status"] == "done"
    reply, = info["comments"]
    assert (reply["persona"], reply["body"], reply["model"]) == ("p", "답변", "fixture")
    assert isinstance(reply["latency_ms"], int) and reply["latency_ms"] >= 0


def test_local_shutdown_interrupts_retry_backoff(board, monkeypatch):
    target = create_post(board)
    retry_started = threading.Event()
    calls = []

    def respond(role, context):
        calls.append(role)
        raise httpx.ConnectTimeout("warming")

    def retry_delay(attempt):
        retry_started.set()
        return 5.0

    monkeypatch.setattr(worker, "retry_delay", retry_delay)
    monkeypatch.setattr(app, "Board", lambda path, personas: board)
    with TestClient(app.create_app(board.path, responder=respond)):
        assert retry_started.wait(2), "worker did not reach retry backoff"
        started = time.monotonic()

    assert time.monotonic() - started < 2
    assert calls == ["p"]
    assert board.detail(target, "tester")["jobs"][0]["status"] == "pending"


def test_local_worker_fails_permanent_error_without_backoff(board, monkeypatch, backoffs, caplog):
    calls = []

    def respond(role, context):
        calls.append(role)
        raise ValueError("private model details")

    info = run_local_reply(board, monkeypatch, respond)

    assert calls == ["p"]
    assert backoffs == []
    assert info["jobs"][0]["status"] == "failed"
    target = info["post"]["id"]
    records = [record for record in caplog.records if record.name == "dead_community.replies"]
    assert [(record.levelno, record.getMessage()) for record in records] == [
        (logging.WARNING, f"target={target} persona=p attempt=1 exception=ValueError"),
    ]


def test_permanent_load_error_fails_and_logs_one_warning(board, caplog):
    target = create_post(board)

    def load_model():
        raise ValueError("private model details")

    worker.process_reply(board, target, "p", load_model)

    assert board.detail(target, "tester")["jobs"][0]["status"] == "failed"
    records = [record for record in caplog.records if record.name == "dead_community.replies"]
    assert [(record.levelno, record.getMessage()) for record in records] == [
        (logging.WARNING, f"target={target} persona=p attempt=1 exception=ValueError"),
    ]


def test_http_failures_do_not_leak_private_data(board, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)  # INFO/DEBUG 로그로 새는 것도 잡는다
    token = "tok-secret-123"
    endpoint = "secret-endpoint.example"
    marker = "private-post-marker-457"
    monkeypatch.setenv("HF_TOKEN", token)
    target = create_post(board, body=marker)
    statuses = iter([503, 400])

    def respond(role, context):
        request = httpx.Request("POST", f"https://{endpoint}/v1/chat/completions",
                                headers={"Authorization": f"Bearer {os.environ['HF_TOKEN']}"},
                                json=context)
        httpx.Response(next(statuses), request=request).raise_for_status()

    def load_model():
        return respond

    with pytest.raises(worker.TemporaryModelError, match="temporarily unavailable"):
        worker.process_reply(board, target, "p", load_model)
    assert board.detail(target, "tester")["jobs"][0]["status"] == "pending"
    worker.process_reply(board, target, "p", load_model, attempt=2)
    assert board.detail(target, "tester")["jobs"][0]["status"] == "failed"

    assert [record.getMessage() for record in caplog.records if record.name == "dead_community.replies"] == [
        f"target={target} persona=p attempt=1 exception=HTTPStatusError status=503",
        f"target={target} persona=p attempt=2 exception=HTTPStatusError status=400",
    ]
    for record in caplog.records:
        for secret in (token, endpoint, marker):
            assert secret not in record.getMessage()
            assert secret not in repr(record.args)
        assert record.exc_info is None


def test_temporary_error_hides_original_exception(board):
    target = create_post(board, body="private-post-marker")

    def load_model():
        raise httpx.ConnectTimeout("https://secret-endpoint.example")

    with pytest.raises(worker.TemporaryModelError) as info:
        worker.process_reply(board, target, "p", load_model)

    # 큐 트레이스백에 httpx URL이 남지 않도록 원인 연결을 끊는다.
    assert info.value.__cause__ is None
    assert info.value.__suppress_context__ is True


def test_retry_delay_schedule_is_exponential_with_cap():
    assert [worker.retry_delay(attempt) for attempt in range(1, 6)] == [2.0, 4.0, 8.0, 16.0, 30.0]


def test_failure_is_logged_even_if_finish_raises(board, caplog):
    target = create_post(board)

    def load_model():
        raise ValueError("private model details")

    def broken_finish(*args, **kwargs):
        raise RuntimeError("db down")

    board.finish = broken_finish
    with pytest.raises(RuntimeError, match="db down"):
        worker.process_reply(board, target, "p", load_model)

    assert [record.getMessage() for record in caplog.records if record.name == "dead_community.replies"] == [
        f"target={target} persona=p attempt=1 exception=ValueError",
    ]


def test_local_worker_fails_after_maximum_temporary_errors(board, monkeypatch, backoffs):
    calls = []

    def respond(role, context):
        calls.append(role)
        raise httpx.ConnectTimeout("warming")

    info = run_local_reply(board, monkeypatch, respond)

    assert calls == ["p"] * worker.MAX_ATTEMPTS
    assert backoffs == list(range(1, worker.MAX_ATTEMPTS))
    assert info["jobs"][0]["status"] == "failed"
    assert info["comments"] == []
