# DPO 연구 스펙 · 이용석 · `yongseok/261209-dpo-tv2`

발제문 5장(도전 실습: 선호쌍으로 DPO 학습하기) 및 7~8장 제출 기준에 따라, 팀 확정 SFT 모델 **`wonho/261207-raft-tv2`(1-epoch)**를 시작점이자 Reference로 삼아 DPO를 수행하는 설계·실행 문서다.

| 항목 | 내용 |
| --- | --- |
| 담당 / 실험 ID | 이용석 · `yongseok/261209-dpo-tv2` |
| 시작점 SFT 모델 | `wonho/261207-raft-tv2` (`MyDrive/dead-community/sft/member3-raft-tv2/adapter`, sha256 `b5658cca…`) |
| 기본 모델 / 리비전 | `unsloth/Qwen3-14B-unsloth-bnb-4bit` / `46105e245750aad3be7fd1d81c21cb03a0e438ed` |
| 저장 형식 | **merge 없이 단일 `r=16` LoRA 어댑터 1개** (`adapter_config.json`, `adapter_model.safetensors`, `tokenizer.json`, `chat_template.jinja`) |
| Reference 전략 | `merge` 없이 `tv2` 단일 어댑터 상태에서 `ref_logps` 사전계산(Step-0 diff 0.0 검증) + 2-pass exact DPO |
| 상태 | `run-r1` 학습 · 복원 검증 · `dev 315` · `test 100` (`tv2` vs `tv2-dpo`) 완료 (사람 최종 검수 대기) |

## 1. 가설과 선호쌍 설계

- **가설**: 확정 SFT(`tv2`)는 말투(`96/100`, dev `304/315`)는 이미 매우 높지만, 정확성+근거 동시 통과(`dev 193/237`, `test 64/75`)에서 **핵심 조건 누락 · 잘못된 `[S#]` 인용 · 지문 밖 숫자/단정** 오답이 남아 있다. `tv2` 자체가 실제로 생성한 커뮤니티 말투 답 중에서 사실/근거가 맞은 답(`chosen`)과 사실/근거가 틀린 답(`rejected`)을 짝지어 `tv2`를 Reference로 DPO 학습하면, **커뮤니티 말투는 유지하면서 정확성·입력 근거 동시 통과가 오른다.**
- **데이터 출처(엄격)**: 공용 학습 문항 `research/training/shared-sft-ids.jsonl`(1,658문항, `data/splits/train.jsonl` 문서만) 중 예외 페르소나(`dry_joker`, `claim_checker`)를 제외한 **일반 6종 페르소나 1,244문항**만 사용한다. `dev`·`final` 문항·문서 누수는 코드에서 차단한다.
- **입력 형식**: `tv2`(RAFT `same_doc`)와 같은 분포인 **정답 지문 + 같은 문서 BM25 방해 지문 최대 3개**(정답 구절이 든 지문 제외, 문항별 결정적 셔플, 3,584토큰 초과 시 방해 지문부터 제거).
- **선호쌍 필터 기준(발제문 5장 준수)**:
  - `chosen`과 `rejected` 모두 커뮤니티 반말 구어(합쇼체/해요체 제외, 길이 비율 ≤ 2.5배)로 맞춰 **단순 말투·길이 차이만 있는 쌍을 제외**한다.
  - `chosen`: 정답 구절 재현율 ≥ 0.70(또는 원문 일치) + 정답 지문 `[S#]` 정확 인용 + 방해 지문 오인용 없음 + 미근거 숫자 없음.
  - `rejected`: 핵심 조건 누락(`recall < 0.45`) / 잘못된 `[S#]` 인용 / 미근거 숫자 / 헛된 근거 부족 주장 중 하나 이상이 있는 실제 `tv2` 오답.

## 2. 학습·평가 설정

- **학습 (Colab L4 22GB)**: 단일 `tv2` `r=16` 어댑터 + `tv2` 사전계산 `ref_logps` 기반 2-pass exact sigmoid DPO, `beta=0.1`, `lr=5e-6`, `cosine`, `warmup_ratio=0.1`, `1 epoch`, `batch=1 × grad_accum=4`, `adamw_8bit`, `bf16`, `max_prompt_length=3584`, `max_length=4096`, `seed=42`.
- **검증 절차**:
  1. Step-0 sanity check: `tv2` 사전계산 `ref_logps` 재계산 오차 `< 1e-4` 확인(`reference == tv2` 증명).
  2. 저장 후 `validate_single_adapter_dir()`로 단일 `r=16` LoRA 4종 파일 및 하위 폴더 부재 확인.
  3. **dev 315문항 3종 비교**: 동일 지정 원문(`dev-gold.jsonl`)으로 **기본 모델 / `tv2` / `tv2-dpo`** 비교 + `tv2` 대비 실제 응답 변경 문항 수 기록.
  4. **새 Colab 복원 검증**: 비공개 HF Hub 제출 SHA(40자리)로 불러와 `comparison_sample.json`의 입력 토큰 ID와 답변 일치 확인. (dev에서 `tv2`보다 나아지지 않으면 발제문 규칙대로 시연은 `tv2` 유지)

## 3. 실행 결과 기록 (실행 후 채움)

| 항목 | 값 |
| --- | --- |
| 입력 파일 (`dpo_inputs.jsonl`) | `1,244`문항 · sha256: `b1e1a4a6b0fe1b52ab0dc3a08aedc822cc89762aeb251a6a04e6666ccb87222f` |
| 선호쌍 (`dpo_pairs.jsonl`) | `79`쌍 (`on_policy` 79) · sha256: `ff76891ff2029899ce2dc54425c6f7f7a61af00508d77b3ed248d543d2c870b1` |
| Step-0 로짓 차이 | `0.000000` (`tv2` `ref_logps` 사전계산) |
| DPO 학습 스텝 / 최종 loss | `20/20 step`, `loss 0.6877`, `margin +0.0110`, `acc 0.67` (`grad_accum=4, lr=5e-6, beta=0.1, 1 epoch`) |
| 어댑터 sha256 (`run-r1`) | `da6725aa2670be39ad6eab87e4a7194437e268af637e6f32f2d3791427f31f70` (`r=16`) |
| 제출 HF Hub 브랜치 / 40자리 SHA | 시연 모델 최종 확정 후 업로드 (현재 Drive 어댑터 보관) |
| 새 Colab 복원 일치 여부 | `일치=True` (`comparison_sample.json`, `input_tokens=2174`) |
| `dev 315` 파일 (`dev-gold.jsonl` `77160923…`) | `dev-dpo-tv2.jsonl` (`315/315`) · sha256: `9936474c847f99496cdff51dc3154a6c69427b111c52c836b16c1b33a75f4285` |
| `test 100` 파일 (`final-gold.jsonl` `4f21d935…`) | `test-dpo-tv2.jsonl` (`100/100`) · sha256: `7baeec3a5ee994884a5d5f38786733bfe88b9fab386494971def013b27f430f3` / `test-tv2.jsonl` (`100/100`) · sha256: `d445ca86e19519511fd54c571ec1d607c9323d681ca706cbdfa1524250219afd` |

### 규칙 기반 대리 지표 비교 (`pair_filter.py` 기준, 사람 최종 판정 전)

| 분할 | 모델 | 말투 | `[S1]` 인용 | 정답 재현율≥0.70 / 일치 | 미근거 숫자 | 종합 통과(`is_good_chosen`) | 빈 답 / 잘림 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dev 315` | `dev-base` | 193/315 (61.3%) | 237/237 | 118/237 (49.8%) | 2/237 | 66/237 (27.8%) | 0 / 0 |
| `dev 315` | `tv2-dpo` (`run-r1`) | 315/315 (100.0%) | 236/237 | 198/237 (83.5%) | 0/237 | 197/237 (83.1%) | 0 / 1 |
| `test 100` | `tv2` (SFT 확정본) | 100/100 (100.0%) | 75/75 | 62/75 (82.7%) | 0/75 | 62/75 (82.7%) | 0 / 0 |
| `test 100` | `tv2-dpo` (`run-r1`) | 100/100 (100.0%) | 75/75 | 63/75 (84.0%) | 0/75 | 63/75 (84.0%) | 0 / 0 |

- `test 100` 응답 변화: 전체 `44/100`문항(채점 대상 `36/75`문항)에서 `tv2`와 다른 답변 생성 (`missing_answer_core` `9 → 8`건 감소).
- 대표 변화 사례:
  - `test:1715` (`curious_newbie`, 정답 `1997년 상하원 의회를 통해`): `tv2`는 연도 `1997년` 누락(`recall 0.5833`) → `tv2-dpo`는 `1997년 상하원 의회를 통해`까지 포함(`recall 1.0`).
  - `test:1110` (`short_anon`, 정답 `지속적으로 관련 기록을 조사･연구하고 수집하는 작업을 진행`): `tv2`(`recall 0.75`) → `tv2-dpo`(`recall 1.0`).
