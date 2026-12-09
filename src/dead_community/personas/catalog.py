"""서비스 페르소나 지시문(prompts/community.yaml) 조회."""
from pathlib import Path

import yaml


def load_prompt():
    return yaml.safe_load(Path("prompts/community.yaml").read_text(encoding="utf-8"))
