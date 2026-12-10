import json
from pathlib import Path

import yaml

from src.dead_community.prompting.packer import ContextPacker


def test_all_personas_across_shared_threads():
    prompt = yaml.safe_load(Path("prompts/community.yaml").read_text())
    packer = ContextPacker(prompt, lambda _: 1, 1792)
    expected = {
        "킹킹이형", "힘내라은비맴", "윤필주_최완규", "돌아와줘_전항록",
        "철민_gang", "1000준석", "압구정로_충정로_이정로", "한방에죽어요",
    }
    personas = prompt["personas"]
    assert {p["nickname"] for p in personas.values()} == expected
    for line in Path("research/evaluation/dev/community-threads.jsonl").read_text().splitlines():
        row = json.loads(line)
        context = {k: row[k] for k in ("post", "parent", "recent", "target")}
        for role, persona in personas.items():
            messages, _ = packer.pack(role, context, [])
            system = messages[0]["content"]
            assert system.startswith(prompt["system"])
            assert system.endswith(prompt["output_check"])
            assert persona.get("instruction_without_evidence", persona["instruction"]) in system
            assert persona.get("example_without_evidence", persona["example"]) in system
            assert prompt["no_evidence"] in system and prompt["source_links"] not in system
            assert "가상 정치 성향:" not in system
            assert all(other["instruction"] not in system for key, other in personas.items() if key != role)
            assert json.loads(messages[1]["content"]) == dict(context, evidence=[])
