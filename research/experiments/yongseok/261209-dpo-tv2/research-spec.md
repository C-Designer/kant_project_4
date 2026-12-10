# DPO 연구 스펙 · 이용석 · `yongseok/261209-dpo-tv2`

발제문 5장(도전 실습: 선호쌍으로 DPO 학습하기) 및 7~8장 제출 기준에 따라, 팀 확정 SFT 모델 **`wonho/261207-raft-tv2`(1-epoch)**를 시작점이자 Reference로 삼아 DPO를 수행하는 설계·실행 문서다.

| 항목 | 내용 |
| --- | --- |
| 담당 / 실험 ID | 이용석 · `yongseok/261209-dpo-tv2` |
| 시작점 SFT 모델 | `wonho/261207-raft-tv2` (`MyDrive/dead-community/sft/member3-raft-tv2/adapter`, sha256 `b5658cca…`) |
| 기본 모델 / 리비전 | `unsloth/Qwen3-14B-unsloth-bnb-4bit` / `46105e245750aad3be7fd1d81c21cb03a0e438ed` |
| 저장 형식 | **merge 없이 단일 `r=16` LoRA 어댑터 1개** (`adapter_config.json`, `adapter_model.safetensors`, `tokenizer.json`, `chat_template.jinja`) |
| Reference 전략 | `merge` 없이 `tv2` 단일 어댑터 상태에서 `ref_logps` 사전계산(Step-0 diff 0.0 검증) + 2-pass exact DPO |
| 상태 | `run-r1` / `run-r2` / `run-r3` 학습 · 복원 검증 · `dev 315` · `test 100` 비교 및 4항목 과적합 점검 완료 (최종 추천 후보: `run-r3`, 사람 최종 검수 및 HF Hub 업로드 대기) |

## 1. 가설과 선호쌍 설계

- **가설**: 확정 SFT(`tv2`)는 말투(`96/100`, dev `304/315`)는 이미 매우 높지만, 정확성+근거 동시 통과(`dev 193/237`, `test 64/75`)에서 **핵심 조건 누락 · 잘못된 `[S#]` 인용 · 지문 밖 숫자/단정** 오답이 남아 있다. `tv2` 자체가 실제로 생성한 커뮤니티 말투 답 중에서 사실/근거가 맞은 답(`chosen`)과 사실/근거가 틀린 답(`rejected`)을 짝지어 `tv2`를 Reference로 DPO 학습하면, **커뮤니티 말투는 유지하면서 정확성·입력 근거 동시 통과가 오른다.**
- **데이터 출처(엄격)**: 공용 학습 문항 `research/training/shared-sft-ids.jsonl`(1,658문항, `data/splits/train.jsonl` 문서만) 중 예외 페르소나(`dry_joker`, `claim_checker`)를 제외한 **일반 6종 페르소나 1,244문항**만 사용한다. `dev`·`final` 문항·문서 누수는 코드에서 차단한다.
- **입력 형식**: `tv2`(RAFT `same_doc`)와 같은 분포인 **정답 지문 + 같은 문서 BM25 방해 지문 최대 3개**(정답 구절이 든 지문 제외, 문항별 결정적 셔플, 3,584토큰 초과 시 방해 지문부터 제거).
- **선호쌍 필터 기준(발제문 5장 준수)**:
  - `chosen`과 `rejected` 모두 커뮤니티 반말 구어(합쇼체/해요체 제외, 길이 비율 ≤ 2.5배)로 맞춰 **단순 말투·길이 차이만 있는 쌍을 제외**한다.
  - `chosen`: 정답 구절 재현율 ≥ 0.70(또는 원문 일치) + 정답 지문 `[S#]` 정확 인용 + 방해 지문 오인용 없음 + 미근거 숫자 없음.
  - `rejected`: 핵심 조건 누락(`recall < 0.45`) / 잘못된 `[S#]` 인용 / 미근거 숫자 / 헛된 근거 부족 주장 중 하나 이상이 있는 실제 `tv2` 오답.

## 2. 학습·평가 설정

- **학습 (Colab L4 22GB)**: 단일 `tv2` `r=16` 어댑터 + `tv2` 사전계산 `ref_logps` 기반 2-pass exact sigmoid DPO, `beta=0.1`, `cosine`, `warmup_ratio=0.1`, `batch=1 × grad_accum=4`, `adamw_8bit`, `bf16`, `max_prompt_length=3584`, `max_length=4096`, `seed=42`.
  - `run-r1`: `79쌍` (`on_policy` 79), `lr=5e-6`, `1 epoch` (`20 step`)
  - `run-r2`: `79쌍` (`on_policy` 79), `lr=1e-5`, `2 epoch` (`40 step`)
  - `run-r3`: `138쌍` (`on_policy` 79 + `tone_tv2_train.jsonl` gold 보강 59), `lr=1e-5`, `1 epoch` (`35 step`)
- **검증 절차**:
  1. Step-0 sanity check: `tv2` 사전계산 `ref_logps` 재계산 오차 `< 1e-4` 확인(`reference == tv2` 증명).
  2. 저장 후 `validate_single_adapter_dir()`로 단일 `r=16` LoRA 4종 파일 및 하위 폴더 부재 확인.
  3. **dev 315문항 3종 비교**: 동일 지정 원문(`dev-gold.jsonl`)으로 **기본 모델 / `tv2` / `tv2-dpo`** 비교 + `tv2` 대비 실제 응답 변경 문항 수 기록.
  4. **새 Colab 복원 검증**: 비공개 HF Hub 제출 SHA(40자리)로 불러와 `comparison_sample.json`의 입력 토큰 ID와 답변 일치 확인. (dev에서 `tv2`보다 나아지지 않으면 발제문 규칙대로 시연은 `tv2` 유지)

## 3. 실행 결과 기록

### 공통 입력 및 선호쌍 · 런별 요약

| 항목 | 값 |
| --- | --- |
| 입력 파일 (`dpo_inputs.jsonl`) | `1,244`문항 · sha256: `b1e1a4a6b0fe1b52ab0dc3a08aedc822cc89762aeb251a6a04e6666ccb87222f` |
| 선호쌍 `pairs` (`run-r1`, `run-r2`) | `79`쌍 (`on_policy` 79) · sha256: `ff76891ff2029899ce2dc54425c6f7f7a61af00508d77b3ed248d543d2c870b1` |
| 보강 원본 (`tone_tv2_train.jsonl`) | `1,554`행 · sha256: `ce33ec10e24c0770a398913d82a0570acb451de14f64829625a9d01b2d5bdcc4` |
| 선호쌍 `pairs_r3` (`run-r3`) | `138`쌍 (`on_policy` 79 + `tv2_gold_fallback` 59, 평균 길이 chosen `68.8자` / rejected `69.7자`) · sha256: `5caff3fc989eca93fb81a8d02ef9bc55fd7c0f83d6d2444878e8c610dac46bd9` |
| Step-0 로짓 차이 (전 런 공통) | `0.000000` (`tv2` `ref_logps` 사전계산) |
| `run-r1` (`79쌍, lr=5e-6, 1ep`) | `20/20 step`, `loss 0.6877`, `margin +0.0110`, `acc 0.67`, `min(chosen) -0.0452` · adapter sha256: `da6725aa2670be39ad6eab87e4a7194437e268af637e6f32f2d3791427f31f70` · 복원 `일치=True (input_tokens=2174)` · dev `9936474c847f99496cdff51dc3154a6c69427b111c52c836b16c1b33a75f4285` · test `7baeec3a5ee994884a5d5f38786733bfe88b9fab386494971def013b27f430f3` |
| `run-r2` (`79쌍, lr=1e-5, 2ep`) | `40/40 step`, `loss 0.5129`, `margin +0.4129`, `acc 1.00`, `min(chosen) -0.0821` · adapter sha256: `a36fa123ab34beb73611be4236abd85c7eaaeb627b947ee657cf776ce72c43d5` · dev `f901ac3b6f412771cdaf4c3e08d42459989325f8d9be5fec8c94ae1202e870cf` · test `9cc2c262319b7bb4368885aec16da13f64385927855ffee211e91e534124df33` |
| **`run-r3` (최종 추천, `138쌍, lr=1e-5, 1ep`)** | `35/35 step`, `loss 0.6209`, `chosen -0.0003`, `rejected -0.1506`, `margin +0.1503`, `acc 1.00`, `min(chosen) -0.0769` · adapter sha256: `95ca73b17b631330d5cdd2394216e45d52568a5fd6099adbe8620a932031a0be` · 복원 `일치=True (input_tokens=2174)` · dev `960454bcb72d9c63bc0f02d49e1127d9d8f28dd2d7a14146bd30781dad1a6460` · test `e102a35869ba52515abc9191d1b63cdf71a363181fc4c4abcd4a2a0686efca52` |
| 기준선 평가 파일 | `dev-gold.jsonl` `77160923…` (`dev-base.jsonl` `0490bd2a…`) / `final-gold.jsonl` `4f21d935…` (`test-tv2.jsonl` `d445ca86e19519511fd54c571ec1d607c9323d681ca706cbdfa1524250219afd`) |
| 제출 HF Hub 브랜치 / 40자리 SHA | 시연 모델 최종 확정 후 업로드 (현재 Drive `/content/drive/MyDrive/dead-community/dpo-tv2/run-r3/adapter` 보관) |

### 규칙 기반 대리 지표 비교 (`pair_filter.py` 기준, 사람 최종 판정 전)

| 분할 | 모델 | 말투 | `[S1]` 인용 | 정답 재현율≥0.70 / 일치 | 미근거 숫자 | 종합 통과(`is_good_chosen`) | 빈 답 / 잘림 | 평균 길이 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dev 315` | `dev-base` | 193/315 (61.3%) | 237/237 (100.0%) | 118/237 (49.8%) | 2/237 | 66/237 (27.8%) | 0 / 0 | 121.4자 |
| `dev 315` | `run-r1` | 315/315 (100.0%) | 236/237 (99.6%) | 198/237 (83.5%) | 0/237 | 197/237 (83.1%) | 0 / 1 | 64.0자 |
| `dev 315` | `run-r2` | 315/315 (100.0%) | 236/237 (99.6%) | 205/237 (86.5%) | 0/237 | 204/237 (86.1%) | 0 / 1 | 63.1자 |
| `dev 315` | **`run-r3`** | **315/315 (100.0%)** | 235/237 (99.2%) | **210/237 (88.6%)** | **0/237** | **208/237 (87.8%)** | 0 / 2 | 67.3자 |
| `test 100` | `tv2` (SFT 확정본) | 100/100 (100.0%) | 75/75 (100.0%) | 62/75 (82.7%) | 0/75 | 62/75 (82.7%) | 0 / 0 | 63.3자 |
| `test 100` | `run-r1` | 100/100 (100.0%) | 75/75 (100.0%) | 63/75 (84.0%) | 0/75 | 63/75 (84.0%) | 0 / 0 | 63.3자 |
| `test 100` | `run-r2` | 100/100 (100.0%) | 75/75 (100.0%) | 63/75 (84.0%) | 0/75 | 63/75 (84.0%) | 0 / 0 | 63.1자 |
| `test 100` | **`run-r3`** | **100/100 (100.0%)** | **75/75 (100.0%)** | **64/75 (85.3%)** | **0/75** | **64/75 (85.3%)** | **0 / 0** | 65.1자 |

- **전이 및 응답 변화**:
  - `dev 315`: `r1 -> r3` `X->O=12, O->X=1` / `r2 -> r3` `X->O=6, O->X=2`.
  - `test 100`: `tv2 -> r3` 전체 `50/100`문항(채점 대상 `38/75`문항) 응답 변화, `X->O=2` (`test:1715`, `test:3270`), **`O->X=0`**, `missing_answer_core` `9 -> 7`건 감소 (`r2 -> r3`도 `X->O=1 ['test:3270'], O->X=0`).
- **대표 변화 사례 (`test 100`)**:
  - `test:1715` (`curious_newbie`, 정답 `1997년 상하원 의회를 통해`): `tv2`는 연도 `1997년` 누락 → `run-r3`는 `1997년 상하원 의회를 통해`까지 포함해 통과.
  - `test:3270` (`curious_newbie`, 정답 `상호 영역을 개방`): `tv2`·`run-r2`는 핵심 구절 `상호 영역을 개방` 누락 → `run-r3`는 `상호 영역을 개방해서 경쟁 가능하게 하자는 거네 [S1]`로 통과.

### `run-r3` 4항목 과적합 점검 결과

1. **학습 곡선 (`train_log.json`)**: `min(rewards/chosen) = -0.0769` (`> -0.2`, chosen 확률 붕괴 없음), `loss 0.6209`, `margin +0.1503`, `acc 1.00`.
2. **응답 길이·잘림 (`test 100`)**: 평균 `65.1자` / 중앙값 `67.5자` (`tv2` 평균 `63.3자` / 중앙값 `64.5자`), 빈 답 `0` / 잘림 `0`.
3. **예외 페르소나 유지 (`test 100`)**:
   - `dry_joker` (`n=13`): 말투 `13/13`, 빈 답 `0` / 잘림 `0`, 평균 `34.5자` / 중앙값 `37.0자` (`tv2` `33.9자` / `31.0자`). (참고: `test:1492` 등 일부 문항에서 표현이 바뀜)
   - `claim_checker` (`n=12`): 말투 `12/12`, 빈 답 `0` / 잘림 `0`, 평균 `71.1자` / 중앙값 `69.0자` (`tv2` `70.7자` / `65.5자`).
4. **역행 여부**: `test 100`에서 `tv2 -> r3` 및 `r2 -> r3` 모두 `O->X = 0`건.
- **후속 결정**: `run-r3` (`lr=1e-5, 1 epoch`)가 과적합·말투 붕괴 없이 `dev 315`와 `test 100` 모두 최고 점수를 기록했으므로 조건부 `lr=5e-6` 재학습(`run-r3b`)은 생략한다.
