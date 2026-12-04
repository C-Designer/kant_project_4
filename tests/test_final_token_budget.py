from pathlib import Path
from unittest.mock import Mock

import yaml

from research.evaluation.generate_dev import generate
from research.evaluation.run_dev import input_budget


def test_final_input_budget_and_generation_request():
    assert input_budget("dev") == 1792
    assert input_budget("final") == 3840
    config = Path("config/generation.yaml").read_text()
    client = Mock()
    client.post.return_value.status_code = 200
    client.post.return_value.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
    generate(client, "https://example.invalid", "test", yaml.safe_load(config), {"id": "test", "messages": []})
    assert client.post.call_args.kwargs["json"]["max_tokens"] == 256
