"""Endpoint 호출(ask_trials.py)을 확인한다. 실제 Endpoint 대신 가짜 응답을 쓴다.

실행 (저장소 루트): uv run --group data-prep --group dev pytest experiments/jeongro/261130-preprocessing-comparison -q
"""

import json

import httpx

from ask_trials import Endpoint, ask_endpoint, find_pending_requests

GENERATION = {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 256, "seed": 42}
ENDPOINT = Endpoint(
    url="http://endpoint.test/v1", model="qwen3-14b-base", token="secret"
)
REQUEST = {"request_id": "train:1|tables", "system": "지시문", "user": "[지문]\n…"}


def make_client(reply) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(reply))


def test_pending_requests_skip_ones_already_answered():
    requests = [{"request_id": "a"}, {"request_id": "b"}, {"request_id": "c"}]
    answers_by_id = {"a": {"status": "ok"}, "b": {"status": "failed"}}

    pending_requests = find_pending_requests(requests, answers_by_id)

    assert [request["request_id"] for request in pending_requests] == ["b", "c"]


def test_endpoint_answer_is_recorded_with_the_shared_generation_settings():
    sent_bodies = []

    def reply_with_answer(request: httpx.Request) -> httpx.Response:
        sent_bodies.append(json.loads(request.content))
        choice = {"message": {"content": "180%이다."}, "finish_reason": "stop"}
        return httpx.Response(200, json={"choices": [choice]})

    with make_client(reply_with_answer) as client:
        answer = ask_endpoint(client, ENDPOINT, GENERATION, REQUEST)

    assert answer["status"] == "ok"
    assert answer["answer"] == "180%이다."
    assert sent_bodies[0]["temperature"] == 0.0
    assert sent_bodies[0]["max_tokens"] == 256


def test_endpoint_failure_is_recorded_without_the_token_or_response_body():
    def reply_with_server_error(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="overloaded")

    with make_client(reply_with_server_error) as client:
        answer = ask_endpoint(client, ENDPOINT, GENERATION, REQUEST)

    assert answer == {
        "request_id": "train:1|tables",
        "model": "qwen3-14b-base",
        "status": "failed",
        "error": "HTTP 503",
    }
