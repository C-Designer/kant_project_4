"""공용 모듈(trial_data.py)이 최종 문항 세트를 막는지 확인한다.

실행 (저장소 루트): uv run --group data-prep --group dev pytest experiments/jeongro/261130-preprocessing-comparison -q
"""

from pathlib import Path

import pytest

from trial_data import check_question_set_is_not_final


def test_final_question_set_is_refused():
    with pytest.raises(SystemExit):
        check_question_set_is_not_final(Path("data/splits/final.jsonl"))
