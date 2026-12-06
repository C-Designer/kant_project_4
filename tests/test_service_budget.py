from pathlib import Path

import yaml

from research.evaluation import evaluation


def test_service_budget_matches_sft_comparison():
    budget = yaml.safe_load(Path("config/generation.yaml").read_text())["service_context"]
    assert budget == {"max_input_tokens": evaluation.MAX_INPUT_TOKENS, "max_new_tokens": evaluation.MAX_OUTPUT_TOKENS}
    assert budget["max_input_tokens"] + budget["max_new_tokens"] <= 4096
