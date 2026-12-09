"""Tests for the wonho tv2 -> DPO input builder, pair filter, sharding, and single-adapter validator."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

EXP_DIR = Path("research/experiments/yongseok/261209-dpo-tv2")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, EXP_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_build_dpo_inputs_train_only_and_excludes_unscored():
    mod = _load("build_dpo_inputs")
    rows, summary = mod.build_dpo_input_rows(gold_only=False, max_distractors=3, token_counter=None)

    # 1,658 공용 train 중 dry_joker·claim_checker(414) 제외 -> 1,244문항
    assert len(rows) == 1244
    assert summary["total_rows"] == 1244
    assert all(r["scored"] is True for r in rows)
    assert all(r["persona"] not in ("dry_joker", "claim_checker") for r in rows)
    assert set(summary["persona_counts"]) == {
        "short_anon",
        "source_regular",
        "notice_regular",
        "curious_newbie",
        "thread_keeper",
        "lurker",
    }

    # dev/final 문항·문서 누수 0건 검증
    from scripts.freeze_splits import read_rows

    forbidden_qids = {r["question_id"] for r in read_rows(mod.DEV_SPLIT)} | {
        r["question_id"] for r in read_rows(mod.FINAL_SPLIT)
    }
    forbidden_docs = {r["doc_id"] for r in read_rows(mod.DEV_SPLIT)} | {
        r["doc_id"] for r in read_rows(mod.FINAL_SPLIT)
    }
    for row in rows:
        assert row["id"] not in forbidden_qids
        assert row["doc_id"] not in forbidden_docs
        payload = json.loads(row["messages"][1]["content"])
        sids = [e["id"] for e in payload["evidence"]]
        assert row["gold_sid"] in sids
        assert 1 <= len(sids) <= 4


def test_pair_filter_accepts_factual_contrast_and_rejects_style_only():
    pf = _load("pair_filter")

    inp = {
        "id": "train:1",
        "doc_id": "doc:1",
        "persona": "short_anon",
        "scored": True,
        "question": "위원장은 어떤 방식으로 뽑아?",
        "answer_text": "위원 중에서 호선한다",
        "gold_sid": "S2",
        "messages": [
            {"role": "system", "content": "sys"},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "post": "위원장은 어떤 방식으로 뽑아?",
                        "target": "위원장은 어떤 방식으로 뽑아?",
                        "parent": None,
                        "recent": [],
                        "evidence": [
                            {"id": "S1", "title": "개정안", "text": "위원은 정개특위 추천 8인과 중앙선관위원장 지명 1인으로 구성한다."},
                            {"id": "S2", "title": "개정안", "text": "위원장은 위원 중에서 호선한다. 임기는 3년이다."},
                        ],
                    },
                    ensure_ascii=False,
                ),
            },
        ],
    }

    # 1) 사실/근거 차이가 명확한 경우 -> 정상 쌍 생성
    cands_good = [
        {
            "id": "train:1",
            "candidates": [
                {"text": "위원장은 위원 중에서 호선함, 그게 끝임 [S2]", "finish_reason": "stop"},
                {"text": "중앙선관위 위원장이 직접 지명해서 뽑음 [S1]", "finish_reason": "stop"},
            ],
        }
    ]
    pairs, summary = pf.build_pairs_from_candidates([inp], cands_good)
    assert len(pairs) == 1
    assert pairs[0]["source"] == "on_policy"
    assert "S2" in pairs[0]["chosen"][0]["content"]
    assert "wrong_passage_citation" in pairs[0]["rejected_reasons"]

    # 2) 둘 다 사실이 맞고 말투/표현만 다른 경우 -> 쌍 생성 금지 (발제문 5장 기준)
    cands_style_only = [
        {
            "id": "train:1",
            "candidates": [
                {"text": "위원 중에서 호선한다고 적혀 있음 [S2]", "finish_reason": "stop"},
                {"text": "위원장은 위원 중에서 호선하는 방식임 [S2]", "finish_reason": "stop"},
            ],
        }
    ]
    pairs2, summary2 = pf.build_pairs_from_candidates([inp], cands_style_only)
    assert len(pairs2) == 0
    assert summary2["stats"]["no_valid_rejected"] == 1

    # 3) rejected가 합쇼체/해요체이면 말투 차이 학습 방지를 위해 제외
    cands_formal = [
        {
            "id": "train:1",
            "candidates": [
                {"text": "위원장은 위원 중에서 호선함 [S2]", "finish_reason": "stop"},
                {"text": "중앙선관위 위원장이 지명합니다 [S1]", "finish_reason": "stop"},
            ],
        }
    ]
    pairs3, _ = pf.build_pairs_from_candidates([inp], cands_formal)
    assert len(pairs3) == 0


def test_pair_filter_skips_paraphrase_and_conceptual_binary_digits():
    pf = _load("pair_filter")

    # 1) '협의를 통해' vs '협의해서' 단순 의역 (같은 [S4]) -> 0쌍
    inp_para = {
        "id": "train:45671",
        "doc_id": "doc:p",
        "persona": "curious_newbie",
        "scored": True,
        "question": "소위원회 위원장은 간사 등과 어떤 절차를 밟지?",
        "answer_text": "협의를 통해",
        "gold_sid": "S4",
        "messages": [
            {"role": "system", "content": "sys"},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "post": "소위원회 위원장은 간사 등과 어떤 절차를 밟지?",
                        "target": "소위원회 위원장은 간사 등과 어떤 절차를 밟지?",
                        "parent": None,
                        "recent": [],
                        "evidence": [
                            {"id": "S4", "title": "회의", "text": "소위원회 위원장은 간사와의 협의를 통해 일시를 정한다."}
                        ],
                    },
                    ensure_ascii=False,
                ),
            },
        ],
    }
    cands_para = [
        {
            "id": "train:45671",
            "candidates": [
                {"text": "간사랑 협의를 통해 정한다는 거임? [S4]", "finish_reason": "stop"},
                {"text": "간사랑 협의해서 정한다는 거, 걍 같이 논의한다는 뜻임? [S4]", "finish_reason": "stop"},
            ],
        }
    ]
    pairs_para, _ = pf.build_pairs_from_candidates([inp_para], cands_para)
    assert len(pairs_para) == 0

    # 2) '가변수(dummy variable)로 계량화'에 개념 설명 '0과 1' 포함 -> ungrounded_number 오탐 금지 (0쌍)
    inp_num = {
        "id": "train:41907",
        "doc_id": "doc:n",
        "persona": "curious_newbie",
        "scored": True,
        "question": "투표참여를 분석에 이용하고자 어떤 조치를 했어?",
        "answer_text": "가변수(dummy variable)로 계량화",
        "gold_sid": "S3",
        "messages": [
            {"role": "system", "content": "sys"},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "post": "투표참여를 분석에 이용하고자 어떤 조치를 했어?",
                        "target": "투표참여를 분석에 이용하고자 어떤 조치를 했어?",
                        "parent": None,
                        "recent": [],
                        "evidence": [
                            {"id": "S3", "title": "설문", "text": "투표참여 여부는 가변수(dummy variable)로 계량화하였다."}
                        ],
                    },
                    ensure_ascii=False,
                ),
            },
        ],
    }
    cands_num = [
        {
            "id": "train:41907",
            "candidates": [
                {"text": "투표참여 가변수(dummy variable)로 계량화한다는 게 숫자로 바꿔서 분석했다는 거 맞음? [S3]", "finish_reason": "stop"},
                {"text": "투표참여가 dummy variable로 계량화되었다는 게 0과 1로 바꿔서 분석했다는 거 맞냐? [S3]", "finish_reason": "stop"},
            ],
        }
    ]
    pairs_num, _ = pf.build_pairs_from_candidates([inp_num], cands_num)
    assert len(pairs_num) == 0


def test_shard_splitting_covers_all_rows_without_overlap():
    sc = _load("sample_candidates_colab")
    rows = [{"id": f"q{i}"} for i in range(101)]
    s0 = sc.select_shard(rows, *sc.parse_shard("0/2"))
    s1 = sc.select_shard(rows, *sc.parse_shard("1/2"))
    assert len(s0) == 51
    assert len(s1) == 50
    assert {r["id"] for r in s0}.isdisjoint({r["id"] for r in s1})
    assert {r["id"] for r in s0} | {r["id"] for r in s1} == {r["id"] for r in rows}


def test_validate_single_adapter_dir(tmp_path: Path):
    td = _load("train_dpo")
    (tmp_path / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32}), encoding="utf-8")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"fake-weights")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")

    info = td.validate_single_adapter_dir(tmp_path, expected_r=16)
    assert info["r"] == 16
    assert len(info["adapter_model_sha256"]) == 64

    # reference 하위 폴더가 남아 있으면 오류
    (tmp_path / "reference").mkdir()
    with pytest.raises(ValueError, match="하위 어댑터 디렉터리"):
        td.validate_single_adapter_dir(tmp_path, expected_r=16)


def test_dpo_step_loss_and_grad_scale_matches_finite_diff():
    import math

    td = _load("train_dpo")

    # 1) pi == ref일 때 loss == log(2), margin == 0
    loss0, gs0, rc0, rr0, m0 = td.dpo_step_loss_and_grad_scale(-10.0, -12.0, -10.0, -12.0, beta=0.1)
    assert math.isclose(loss0, math.log(2.0), rel_tol=1e-9)
    assert m0 == 0.0
    assert rc0 == 0.0 and rr0 == 0.0
    assert math.isclose(gs0, -0.05, rel_tol=1e-9)

    # 2) 유한차분으로 dL/dpi_c == grad_scale, dL/dpi_r == -grad_scale 검증
    pi_c, pi_r, ref_c, ref_r, beta = -8.5, -13.0, -10.0, -12.0, 0.1
    loss, gs, rc, rr, margin = td.dpo_step_loss_and_grad_scale(pi_c, pi_r, ref_c, ref_r, beta=beta)
    assert margin > 0.0 and loss < math.log(2.0)

    eps = 1e-6
    loss_cp, *_ = td.dpo_step_loss_and_grad_scale(pi_c + eps, pi_r, ref_c, ref_r, beta=beta)
    loss_cm, *_ = td.dpo_step_loss_and_grad_scale(pi_c - eps, pi_r, ref_c, ref_r, beta=beta)
    fd_c = (loss_cp - loss_cm) / (2 * eps)
    assert math.isclose(gs, fd_c, rel_tol=1e-6)

    loss_rp, *_ = td.dpo_step_loss_and_grad_scale(pi_c, pi_r + eps, ref_c, ref_r, beta=beta)
    loss_rm, *_ = td.dpo_step_loss_and_grad_scale(pi_c, pi_r - eps, ref_c, ref_r, beta=beta)
    fd_r = (loss_rp - loss_rm) / (2 * eps)
    assert math.isclose(-gs, fd_r, rel_tol=1e-6)


def test_pair_filter_tv2_gold_fallback_remaps_citation():
    pf = _load("pair_filter")

    inp = {
        "id": "train:99",
        "doc_id": "doc:99",
        "persona": "short_anon",
        "scored": True,
        "question": "위원회는 어떻게 구성해?",
        "answer_text": "국회 추천 8인과 위원장 지명 1인",
        "gold_sid": "S4",
        "messages": [
            {"role": "system", "content": "sys"},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "post": "위원회는 어떻게 구성해?",
                        "target": "위원회는 어떻게 구성해?",
                        "parent": None,
                        "recent": [],
                        "evidence": [
                            {"id": "S1", "title": "개요", "text": "임기는 3년으로 한다."},
                            {"id": "S2", "title": "배경", "text": "법안을 발의하였다."},
                            {"id": "S3", "title": "예산", "text": "예산안을 편성한다."},
                            {"id": "S4", "title": "구성", "text": "위원회는 국회 추천 8인과 위원장 지명 1인으로 구성한다."},
                        ],
                    },
                    ensure_ascii=False,
                ),
            },
        ],
    }
    # on-policy 후보는 모두 틀림 (chosen 없음, rejected만 있음)
    cands = [
        {
            "id": "train:99",
            "candidates": [
                {"text": "결론: 임기는 3년으로 정해짐, 개간단 [S1]", "finish_reason": "stop"},
            ],
        }
    ]
    # tone_tv2_train.jsonl에서는 [S2]였으나 현재 입력에서는 gold_sid=S4인 경우
    tv2_gold = {"train:99": "결론: 국회 추천 8인과 위원장 지명 1인으로 구성함, 개간단 [S2]"}
    pairs, summary = pf.build_pairs_from_candidates([inp], cands, tv2_gold_by_id=tv2_gold)
    assert len(pairs) == 1
    assert pairs[0]["source"] == "tv2_gold_fallback"
    assert "[S4]" in pairs[0]["chosen"][0]["content"]
    assert "[S2]" not in pairs[0]["chosen"][0]["content"]
    assert summary["stats"]["paired_tv2_gold_fallback"] == 1
