"""create_app을 여러 번 불러도 속도 제한 기록이 섞이지 않는다."""
from fastapi.testclient import TestClient

from src.dead_community.app import create_app


def test_two_apps_do_not_share_rate_limit_state(tmp_path):
    # 같은 호스트에서 쓰기 요청 30개까지 허용하고 31번째부터 429다.
    one = TestClient(create_app(tmp_path / "one.db", worker=False), client=("10.9.0.1", 1))
    two = TestClient(create_app(tmp_path / "two.db", worker=False), client=("10.9.0.1", 1))
    with one, two:
        for _ in range(30):
            assert one.post("/api/notifications/read", json={"last_id": 0}).status_code == 200
        assert one.post("/api/notifications/read", json={"last_id": 0}).status_code == 429
        assert two.post("/api/notifications/read", json={"last_id": 0}).status_code == 200
