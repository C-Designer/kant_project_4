# yongseok/261204-rft

3인 SFT 비교의 팀원 1 · RFT 실험이다. 가설, 공통 조건, 결과는 [연구 스펙](research-spec.md)에 적고, 이 문서는 코드와 실행 순서만 다룬다.

## 한 줄 요약
첫 SFT의 정답(짧은 발췌, 중앙값 16자)을 기본 모델이 직접 쓴 답 중 검사를 통과한 답으로 바꾼다(Rejection Fine-Tuning). 통과한 답이 없으면 기존 정답을 그대로 쓴다. 첫 SFT의 정확성 실패가 주로 핵심 누락이었기 때문이다.

## 입력 (`build_inputs.py`)

| 항목 | 값 |
|---|---|
| 문항 / 문서 / 지문 | 1,658 / 445 / 1,614 (공용 `research/training/shared-sft-ids.jsonl`) |
| 서로 다른 (지문, 정답) 묶음 | 1,658 |
| 입력 평균 / 최대 토큰 | 543 / 1,472 (한도 3,584. 넘으면 자르지 않고 `input-dropped.jsonl`로 뺀다) |

- 입력은 정답 지문 1개, 지시문은 `prompts/qa.yaml`이다. 학습 데이터에는 community.yaml을 쓰지 않는다.

## 후보 생성 (`sample_candidates.py`)

| 항목 | 값 |
|---|---|
| 모델 | 기본 모델 Endpoint `qwen3-14b-base` (`.env`의 `HF_ENDPOINT_URL`, `HF_TOKEN`) |
| 문항당 후보 | 4개 (기본 모델 dev 답의 필터 통과율이 62%라 4개면 대부분 1개 이상 통과) |
| 샘플링 | temperature 0.7 · top_p 0.8 · top_k 20 · 출력 ≤ 512 · seed `42:<문항 ID>` |
| 보관 | `candidates.jsonl`은 seed만으로 완전히 재현되지 않으므로 sha256과 함께 드라이브에 둔다 |

## 필터 (`rft_filter.py`)

후보 하나를 다음 순서로 검사하고, 하나라도 걸리면 뺀다.

| 검사 | 기준 |
|---|---|
| 잘림·반복·사고 태그·외국 문자 | `finish_reason`이 stop이 아니거나 문장이 끝나지 않음, 같은 문장 반복, `<think>`, 입력에 없는 한자·가나(예: "국会不会") |
| 참조 답 포함 | 참조 답 글자 bigram의 80% 이상이 답에 있음 |
| 입력 근거 | 문장마다 글자 bigram의 60% 이상이 실제 입력(지문+질문)에 있음. 답의 숫자는 모두 입력에 있음 |
| 답이 있는데 "찾을 수 없다" | 참조 답이 입력에 있는데 "명시되어 있지 않", "찾을 수 없" 등을 쓰면 뺌 |
| 길이 | 300자 이하 |

통과한 후보가 여러 개면 해석 표현("즉,", "볼 수 있" 등)이 없는 것 → 입력 근거 비율이 높은 것 → 짧은 것 순으로 하나를 고른다.

### 기준을 정한 방법 (`calibrate_filter.py`)
기본 모델의 dev 315문항 답(팀 확정 판정)에 필터를 돌려 사람 판정과 비교했다.

| | 값 |
|---|---|
| 필터 통과 | 195/315 |
| 통과한 답 중 두 기준 동시 통과(정밀도) | 187/195 (95.9%) |
| 필터 없이 기본 모델 답 전체의 동시 통과율 | 270/315 (85.7%) |
| 사람이 미흡으로 판정한 답 중 필터가 뺀 것 | 37/45 |

- 정밀도를 우선했다. 기준을 더 풀면 통과는 늘지만 정밀도가 93~95%로 떨어진다.
- 필터가 못 거르는 오류는 주로 지문 단어를 그대로 쓰면서 관계를 잘못 잇는 해석이다. 그래서 학습 전에 사람이 표본 50개를 확인한다.
- 해석 표현은 사람 판정과 상관이 약해서(해석 표현이 있는 답 60개 중 미흡 10개 17%, 없는 답 255개 중 35개 14%) 탈락 조건이 아니라 고르는 순서에만 쓴다.

## 학습 데이터 (`build_train.py`)

`outputs/rft/`에 `train.jsonl`(학습용 messages. 후보 4개가 모두 떨어진 문항은 기존 정답 구절을 쓰고 `answer_source`를 `reference`로 남긴다), `dropped.jsonl`(길이 한도를 넘어 뺀 문항과 이유), `rejected.jsonl`, `dpo-candidates.jsonl`, `review-sample.csv`(사람 확인 50개), `train-summary.json`(개수, 탈락 이유, `train_sha256`, `candidates_sha256`)을 쓴다. 길이는 입력 ≤ 3,584 · 답 ≤ 512 · 합계 ≤ 4,096토큰이고, 넘치면 자르지 않고 뺀다.

## 학습 (`train_rft.py`, `train_rft_colab.ipynb`)

공통 스펙 값을 코드에 직접 적었다: QLoRA r 16 · alpha 32 · dropout 0 · 7개 모듈, 배치 1 × 누적 8, 학습률 2e-4, 1 epoch, adamw_8bit, linear, warmup 0.03, weight decay 0.01, max grad norm 1.0, 체크포인트 50 step마다 최근 3개, loss 10 step마다, 학습 중 평가 없음. step 수는 학습 예시 수 ÷ 8을 올림한 값이다(1,658개가 다 남으면 208 step, 마지막 step은 2개만 누적). 드라이브 `sft/member1-rft-r<k>/`에 `adapter/`, `checkpoints/`, `train_log.json`, `config.json`이 남는다.

## 실행 순서 (저장소 루트, Windows는 `python -X utf8`)

```bash
python -X utf8 -m research.experiments.yongseok.261204-rft.calibrate_filter     # 필터 기준 확인
python -X utf8 -m research.experiments.yongseok.261204-rft.build_inputs         # 공용 1,658문항 입력
python -X utf8 -m research.experiments.yongseok.261204-rft.sample_candidates --limit 40 --workers 4   # 시험 실행
python -X utf8 -m research.experiments.yongseok.261204-rft.build_train          # 통과율·탈락 이유 확인
python -X utf8 -m research.experiments.yongseok.261204-rft.sample_candidates --workers 4              # 전체(이어서 뽑음)
python -X utf8 -m research.experiments.yongseok.261204-rft.build_train          # train.jsonl과 train_sha256
```

그다음 `train.jsonl`을 드라이브 `MyDrive/dead-community/sft/member1-rft-r1/`에 올리고, 이 코드를 올린 커밋 SHA와 `train_sha256`을 `train_rft_colab.ipynb` 1절에 넣어 L4에서 실행한다. dev 답은 `research/evaluation/evaluation_colab.ipynb` 마지막 셀 두 줄(`model_name`, `adapter_dir`)을 바꿔 만든다.

## 남은 일
- [ ] 시험 실행 40문항: 문항당 통과 후보 수, 속도, 탈락 이유 확인
- [ ] 전체 1,658문항 생성과 필터
- [x] `review-sample.csv` 50개 확인(2026-12-05, Opus 대리 판정): 정확성 50/50 · 입력 근거 49/50, 동시 통과 98%라 필터 기준은 그대로 둔다. 답에 중국어 글자가 섞인 후보("국会不会" 등)가 있어 `foreign_script` 탈락을 더했다
- [ ] 실행 횟수(세 명이 같은 횟수, 팀 결정 대기)
