"""OpenAI 키를 .env에서 읽어 환경변수에 넣는다. 값은 출력하지 않는다(키는 .env에만 둔다)."""

import os
from pathlib import Path


# .env에 키가 없다. 실행을 멈춘다.
# 예: 팀프로젝트4\.env에 OPENAI_API_KEY 줄이 없을 때.
class MissingKeyError(RuntimeError):
    pass


# .env에서 OPENAI_API_KEY만 읽어 환경변수에 넣는다. 지금 폴더부터 위로 세 단계까지 찾는다.
# 예: rag-run에서 돌리면 팀프로젝트4\.env를 찾는다. 돌려주는 값은 쓴 파일 경로(이미 환경에 있으면 None).
def load_api_key(env_file: Path | None, start_dir: Path | None = None) -> Path | None:
    if os.getenv("OPENAI_API_KEY"):
        return None
    start_dir = start_dir or Path.cwd()
    candidates = (
        [env_file]
        if env_file
        else [
            start_dir / ".env",
            *[parent / ".env" for parent in start_dir.parents[:3]],
        ]
    )
    for candidate in candidates:
        value = _read_env_value(candidate, "OPENAI_API_KEY")
        if value:
            os.environ["OPENAI_API_KEY"] = value
            return candidate
    raise MissingKeyError("OPENAI_API_KEY가 든 .env를 못 찾았다")


# .env 파일에서 이름 하나의 값을 읽는다. 따옴표·BOM·줄끝 공백은 뗀다. 파일이 없으면 None.
# 예: _read_env_value(Path(".env"), "OPENAI_API_KEY")
def _read_env_value(path: Path, name: str) -> str | None:
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        key, separator, value = line.strip().partition("=")
        if separator and key.strip() == name:
            return value.strip().strip('"').strip("'") or None
    return None
