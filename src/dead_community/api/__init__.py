"""HTTP 계층: 입력 모델, 미들웨어, 라우터. create_app이 이 조각들을 조립한다."""
from pathlib import Path

STATIC = Path(__file__).parents[1] / "static"
