import httpx
import pytest

from tasks import process_reply
from src.dead_community.board.store import Board


def test_queue_model_warmup_and_duplicate_delivery(tmp_path):
    board = Board(tmp_path / "board.db", {"p": {"nickname": "테스트"}})
    target = board.create(title="질문", body="법안", owner="tester", password="pw", prefix=None, name="guest")
    class Model:
        model = "fixture"
        def __call__(self, role, context):
            return "답변", []

    def unavailable():
        raise httpx.ConnectTimeout("warming")

    with pytest.raises(RuntimeError, match="temporarily unavailable"):
        process_reply(board, target, "p", unavailable)
    assert board.next_job(target, "p") is not None
    process_reply(board, target, "p", unavailable, attempt=5)
    assert board.detail(target, "tester")["jobs"][0]["status"] == "failed"
    board.retry(target, "tester")
    process_reply(board, target, "p", Model)
    process_reply(board, target, "p", Model)
    assert len(board.detail(target, "tester")["comments"]) == 1
