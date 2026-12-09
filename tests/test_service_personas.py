import json
from pathlib import Path

import yaml

from src.dead_community.prompting.packer import ContextPacker


def test_all_personas_across_shared_threads():
    prompt = yaml.safe_load(Path("prompts/community.yaml").read_text())
    packer = ContextPacker(prompt, lambda _: 1, 1792)
    expected = {
        "킹킹이형": "중도우파", "힘내라은비맴": "중도좌파", "윤필주_최완규": "중도좌파",
        "돌아와줘_전항록": "극좌파", "철민_gang": "극좌파", "1000준석": "중도우파",
        "압구정로_충정로_이정로": "극우파", "한방에죽어요": "극우파",
    }
    personas = prompt["personas"]
    assert {p["nickname"]: p["orientation"] for p in personas.values()} == expected
    for line in Path("research/evaluation/dev/community-threads.jsonl").read_text().splitlines():
        row = json.loads(line)
        context = {k: row[k] for k in ("post", "parent", "recent", "target")}
        for role, persona in personas.items():
            messages, _ = packer.pack(role, context, [])
            system = messages[0]["content"]
            assert system.startswith(prompt["system"])
            assert system.endswith(prompt["output_check"])
            assert persona["instruction"] in system and persona["example"] in system
            assert "가상 정치 성향: " + persona["orientation"] in system
            assert all(other["instruction"] not in system for key, other in personas.items() if key != role)
            assert json.loads(messages[1]["content"]) == dict(context, evidence=[])
