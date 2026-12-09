# 사후 정리 · 연구 스펙 · 팀원 3 · RAFT tv2_backup 검증

> **사후 정리.** 학습과 평가가 끝난 뒤 작성했고, 실행 전에 커밋한 설계는 없다. 1~3절은 학습 설정(`config.json`), 학습 코드 주석, manifest(`tone_tv2_backup_manifest.json`), 학습 로그(`member3-raft-tv2_backup_log.jsonl`, `train_log.json`)를 보고 채웠다. 판정은 모두 **AI 블라인드 1차**이고 사람 검수는 반영하지 않았다. 기록에서 찾지 못한 값은 칸에 이유를 적었다.

흐름: ① dev로 튜닝해 최고 설정 1개 선정 → ② dev에서 4개 모델 비교 → ③ test에서 같은 4개 모델을 한 번씩 평가 → ④ 결과를 직접 확인해 최종 모델 1개 선정. 이 문서는 팀원 3 RAFT의 백업 학습 실행(tv2_backup)을 dev에서 기존 tv2와 비교한 검증 기록이다.

| 항목 | 내용 |
| --- | --- |
| 담당 | 김창동 (검증·평가) · 학습 설계: 유원호 · 팀원 3 |
| 방법 | RAFT (정답 지문 + 같은 문서 방해 지문으로 학습) + 페르소나 커뮤니티체 정답. 원 설계는 [유원호 RAFT 스펙](../../wonho/261207-raft-tv2/research-spec-v2.md) |
| 실험 ID | `changdong/261209-raft-tv2_backup-eval` |
| 학습 설정의 실험 ID | `wonho/<YYMMDD>-raft-tv2_backup`. `config.json`과 `run_definition.json`에 이 자리표시자가 그대로 기록돼 있다(출처 메모: '날짜는 실행하는 날 채움 (미정)'). 날짜가 채워지지 않은 채 실행됐다. 이 문서가 평가한 학습 실행과 같은 실행이다 |
| 드라이브 폴더 | 학습 `MyDrive/dead-community/sft/member3-raft-tv2_backup/` · 평가 결과 `MyDrive/dead-community/eval/member3-raft/tv2_backup/dev_{s584,e1,e2}/` |
| 설계 커밋 | 없음 (사후 정리, 7절 참고) |
| 상태 | dev 비교까지 (AI 블라인드 1차). test는 열지 않음: 백업 실행이라 test 대상이 아니다 |

## 1. 가설과 방법

| 항목 | 내용 |
| --- | --- |
| 가설 | 실행 전 가설 문서는 없다. `config.json`에 적힌 의도는 "tv2 입력 유지, 3 epoch, 채점 6종 정답만 재작성 (정확성 보강, 커뮤니티체 tv2 수준)"이다. 즉 입력은 tv2와 같게 두고, 채점 대상 6종 페르소나의 정답을 다시 쓰고 3 epoch 학습하면 정확성이 tv2보다 오르고 말투는 tv2 수준을 유지한다고 본 것으로 읽힌다 |
| 기준 실행 | r1 (`runs/run01.json`, sha256 `b8ce7f31…`) |
| 학습 데이터를 만드는 방법 | ① **입력**: r1에서 `SYSTEM_PROMPT` r1 → `community`, `SOURCE_FILTER` all → `same_doc`(정답과 같은 문서만)로 바꿨다. 입력(system·user)은 1,554행 모두 tv2 학습 파일과 같다. ② **정답**: manifest의 mode는 "tv2_backup (Codex 커뮤니티체 재작성)", reason은 "예비 정답의 사실·근거 유지, 채점 6종 커뮤니티체 강화 · 3 epoch"이다. 1,554행 중 채점 6종 1,243행은 Codex가 다시 썼고, 311행(dry_joker 207 + claim_checker 104)은 tv2 정답 그대로다. 작성 기준 writer_guide sha256 `8e323c5f…`, 검사 check_tv2 sha256 `219ddc4c…` |
| 방법 고유 파라미터 | use_options: `MAX_DISTRACTORS` 3 · `KEEP_WHEN_REDUCE` high · `GOLD_POSITION` random · `DISTRACTOR_ORDER` rank · `SOURCE_FILTER` same_doc · `SYSTEM_PROMPT` community |
| 방해 지문 | 문항당 1~3개. 같은 분할 문서 중 BM25 점수 > 0 상위 20개에서 시드 `42:<문항 id>`로 추첨 |
| 방해 지문 수 분포 (학습 파일) | 0개 714 · 1개 505 · 2개 241 · 3개 94행 (방해 지문 총 1,269개). 만들 때는 1~3개인데 0개 행이 있는 것은 `same_doc` 적용 뒤 다른 문서 지문이 빠진 결과로 보인다. 분포는 원호님 tv2 스펙 3절 기록과 같다 |
| 정답 지문 위치 | S1 1,068 · S2 346 · S3 115 · S4 25 |
| 실행 횟수 | 1회 (백업 실행). 체크포인트 3개(195·390·584 step)를 평가했다 |
| dev 최고 설정 선정 기준 | 해당 없음. 공통 규칙에 따라 최종 어댑터(584 step)를 공식 값으로 쓴다(4절) |

가공 전후 예시 2개 (원래 정답 구절은 `data/datasets/finance-legal-mrc/train_candidates.jsonl`의 `answer_text`):

| train ID | 질문 | 입력 지문 구성 | 원래 정답 구절 | tv2 학습 정답 | 바꾼 학습 정답 (tv2_backup) |
| --- | --- | --- | --- | --- | --- |
| train:56840 (thread_keeper) | 노태우 정부는 통일방안 시안을 마련한 후 어떤 과정을 거쳐 정부의 공식 입장으로 완성했어 | 지문 2개 (방해 1 + 정답), 정답은 S2 | 공청회를 열어 민의를 수렴하고 국회 차원의 공론화 과정을 거쳐서 | 얘들아 질문은 시안 다음 과정이었다고. 전국 단위 공청회를 열어 민의를 수렴하고 국회 차원의 공론화 과정을 거쳐서 공식 통일방안으로 발표함 [S2] | 시안에서 공식안까지 절차가 개많았네. 전국에서 공청회를 열어 민의를 수렴하고 국회 차원의 공론화 과정을 거친 뒤 정부의 공식 통일방안으로 발표했어 [S2] |
| train:3152 (short_anon) | 대법원이 전원합의체 판결을 내린 뒤로 노사는 임금체계를 어떻게 바꿔야 해 | 지문 3개 (방해 2 + 정답), 정답은 S3 | 「근로기준법」상 통상임금의 입법취지에 부합하도록 | 한줄요약: 「근로기준법」상 통상임금의 입법취지에 부합하도록 임금체계 개편하면 끝, 개쉽 [S3] | 「근로기준법」상 통상임금의 입법취지에 부합하도록 노사가 임금체계를 다시 짜야 해. 뭘 통상임금에 넣을지가 흐리면 교섭 때 ㅈㄴ 꼬이니까. [S3] |

두 예시 모두 사실·인용은 유지됐지만, tv2 정답에 있던 페르소나 행동(thread_keeper의 "질문은 ~였다고" 되돌리기, short_anon의 한 줄 요약)이 다시 쓴 정답에서 빠졌다(7절 에폭별 분석).

## 2. 공통 조건 (세 명 동일)

2026-12-04 공통 파라미터 최종본 기준이고, 바꾼 점은 두 가지다. test를 100문항으로 바꿨고, 각자 정하던 평가 지시문을 서비스 지시문 `prompts/community.yaml` v5로 통일했다. 값은 학습·평가 코드에 직접 적는다(패키지 기본값에 기대지 않는다).

- [ ] 아래 값을 모두 그대로 썼다. → epoch·저장 간격·학습 행 수·완료 step·dev 시험지·판정 방식이 다르다. 이 절 맨 아래 표에 적었다.

**데이터**

| 항목 | 값 |
| --- | --- |
| train | 공용 1,658문항 `research/training/shared-sft-ids.jsonl` (PR #31, 커밋 `ada5554`). 같은 지문·같은 답 묶음당 1문항, 문서당 최대 10개, 445문서. 학습에는 train 문서만 쓴다 |
| dev | 315문항 `data/splits/dev.jsonl` |
| test | 100문항 `data/splits/final.jsonl` |
| 시험지 형식 | 문항 ID·지시문·입력 형식·페르소나 배정은 같다(아래 평가 표). evidence에 정답 지문 말고 무엇을 더 넣을지(방해 지문 등)는 각자 방식이고, 시험지 파일은 서로 공유하지 않는다 |
| 채점 정답 | 원래 팀 정답 구절 (`data/datasets/finance-legal-mrc/`의 `answer_text`) |
| 무작위 요소 | seed 42. 데이터 생성은 문항별 `42:<문항 ID>`. 방해 지문 등은 같은 split의 문서에서만 뽑는다 |

**학습** (모든 실행에 같게)

| 항목 | 값 |
| --- | --- |
| 모델 | `unsloth/Qwen3-14B-unsloth-bnb-4bit` 리비전 `46105e245750aad3be7fd1d81c21cb03a0e438ed` · 4bit QLoRA · bf16 · thinking 꺼짐 |
| 환경 | Colab L4 · unsloth 2025.10.12 · transformers 4.56.2 · peft 0.17.1 · trl 0.23.0 · torch 2.8.0 |
| LoRA | r 16 · alpha 32 · dropout 0 · q, k, v, o, gate, up, down · DoRA·rsLoRA 안 씀 |
| 최적화 | 배치 1 × 누적 8 · 학습률 2e-4 · 1 epoch(약 207 step) · adamw_8bit · linear · warmup 0.03 · weight decay 0.01 · max grad norm 1.0 · gradient checkpointing "unsloth" · seed 42 |
| 길이·loss | 최대 4,096토큰(입력 ≤ 3,584, 출력 ≤ 512) · 답변 토큰만 loss · packing 안 함 · 넘치면 자르지 않고 '만들 수 없는 문항'으로 분류 |
| 학습 지시문 | 각자 방식(1절에 적는다). `community.yaml` v5와 페르소나를 학습 데이터에 써도 된다(2026-12-06 변경). 쓰면 버전·페르소나 배정 방식을 1절에 적는다 |
| 저장 | 체크포인트 50 step마다 최근 3개 · loss 10 step마다 · 학습 중 평가 안 함 · 최종 어댑터는 학습이 끝난 상태(중간 체크포인트를 골라 쓰지 않음) · 폴더에 `adapter/`, `checkpoints/`, `train_log.json`, `config.json`(공통값과 방법 고유 값을 함께 적음) |
| 공유 | 최종 선택한 실행의 `adapter/`를 다른 두 명에게 보기 권한으로 공유. Hub에는 최종 선정 모델 1개만 올린다 |

`config.json`에서 공통값과 같음을 확인한 값: 베이스 모델·리비전, LoRA r 16 · α 32 · dropout 0 (7개 모듈), 학습률 2e-4, 배치 1 × 8, adamw_8bit, linear, warmup 0.03, weight decay 0.01, bf16, 최대 4,096 (입력 3,584 / 출력 512, 자르지 않음), 답변 토큰만 loss. 패키지는 unsloth 2025.10.12 · transformers 4.56.2 · peft 0.17.1 · trl 0.23.0 · torch 2.8.0, GPU NVIDIA L4.

**평가** (4개 모델 모두 같게)

| 항목 | 값 |
| --- | --- |
| 평가 지시문 | `prompts/community.yaml` version 5 (커밋 `743f1e2`, sha256 `367d451d138b46f381adc6c92cbfaba9cb4d729bb4d71649768e951eeea309f1`)로 고정. dev 튜닝·dev 4모델 비교·test 평가에 모두 쓰고, 저장소 파일이 바뀌어도 이 비교는 v5를 쓴다 |
| 평가 입력 | 서비스 `ReplyModel.pack`(`src/dead_community/rag/service.py`)과 같이 조립하되 자르는 단계는 쓰지 않는다. system은 `system` → `가상 정치 성향: <orientation>` → `instruction` → `말투 예시(현재 대화와 무관): <example>` → `output_check`를 줄바꿈으로 잇는다(닉네임·설명은 넣지 않음). user는 JSON `{"post": 질문, "target": 질문, "parent": null, "recent": [], "evidence": [{"id": "S1", "title": 문서 제목, "text": 지문}, …]}`이다. 검색하지 않고 evidence에 정답 지문을 반드시 넣는다. 세 명이 같은 변환 코드 `research/evaluation/community_inputs.py`를 쓴다. `python -m research.evaluation.community_inputs --split dev`(test는 `--split final`)로 정답 지문만 넣은 시험지를 만들고, 다른 지문을 더 넣을 때는 이 코드의 `messages()`에 지문 목록을 넘긴다 |
| 페르소나 배정 | 8종 모두, 문항마다 1개. split별로 문항 ID를 sha256(`persona-v1:<문항 ID>`) 16진수 오름차순으로 정렬하고 `community.yaml`의 personas 순서(short_anon → … → lurker)대로 돌아가며 배정한다. 4개 모델과 세 명이 같은 배정을 쓴다. dev 315는 페르소나별 39~40개, test 100은 12~13개다. 배정표는 `research/evaluation/dev/community-personas.jsonl`, `research/evaluation/final/community-personas.jsonl`이다 |
| 생성 | temperature 0 · top_p 1 · seed 42 · 출력 ≤ 512 · 입력 ≤ 3,584 · thinking 꺼짐 · repetition penalty 1.0 · eos에서 종료 · 위 토크나이저의 Qwen3 채팅 템플릿 |
| 입력 길이 | 위 형식에 정답 지문만 넣으면 입력은 dev 최대 1,843 · test 최대 2,124토큰이다(2026-12-04 측정). 서비스 한도(입력 1,792 · 출력 256)로는 dev 2 · test 19문항이 넘치므로 이 비교는 위 생성 값을 쓴다 |
| 입력 초과 | 자르지 않고 멈춘다. 시험지 오류로 처리한다 |
| 실행 | 각자 Colab L4 · 패키지는 학습과 같음 · unsloth 추론 모드 · 배치 1 · 베이스 4bit + 드라이브 어댑터. 기본 모델은 같은 방식으로 어댑터 없이 |
| 봉인 | dev로 최고 설정을 고를 때까지 test를 열지 않는다. 시험지·배정표 sha256을 첫 평가 전에 적고 평가마다 다시 확인한다. 다르면 중단한다 |
| 채점 | 정확성 + 입력 근거(`docs/evaluation/first-sft-adoption.md`). 주지표는 두 기준 동시 통과 수. 빈 답은 입력 근거 미충족이고, 답을 하지 않은 답글(감상·되묻기만)은 '해당 없음'으로 빼지 않고 정확성 X로 센다. 공통 20문항 합의, 개선·유지·악화, 오답 원인 3종(`docs/01-assignment-brief.md`)은 팀 기존 방식 그대로 세 명이 같게 적용한다 |
| 채점 대상 | 돌아와줘_전항록(`dry_joker`)·철민_gang(`claim_checker`)은 일부러 틀리게 만든 페르소나다. 이 둘에 배정된 문항은 답은 생성하되 정확성·입력 근거는 채점하지 않는다. 채점 대상은 dev 237 · test 75문항이다 |
| 말투 | 배정 페르소나의 말투를 따랐는지 전체 문항(dev 315 · test 100)에 O/X를 따로 단다. 주지표에 넣지 않는다. 댓글 맥락은 부모·주변 댓글이 없는 입력이라 쓰지 않는다(`docs/06-community-evaluation.md`) |
| 정답 loss | 방법마다 dev 문항을 자기 방식으로 바꾼 파일(줄마다 `id`·`messages`·`answer`, messages는 system·user만)을 만들고 sha256을 적는다. dev 315문항을 모두 넣고, 자기 방식으로 만들 수 없는 문항은 원래 `answer_text`로 채운다. 모델 4개가 이 파일의 정답을 얼마나 잘 맞히는지 `python -m research.evaluation.evaluation loss`로 잰다. 전항록·철민 78문항은 빼고 채점 대상 237문항으로 재며, 정답 토큰만 평균하고 끝 토큰은 뺀다. test는 loss를 재지 않는다 |

**다르게 쓴 값**

| 항목 | 공통값 | 쓴 값 | 이유 |
| --- | --- | --- | --- |
| epoch | 1 epoch (약 207 step) | 3 epoch, `max_steps` 585 | `config.json` 의도 "3 epoch" |
| 체크포인트 저장 | 50 step마다 최근 3개 | 65 step마다 최대 9개 (585 ÷ 9 = 65). 드라이브에 남은 것은 `checkpoint-195`, `checkpoint-390`, `adapter`(584 step) | 학습 코드 `train_raft_sft_tv2_backup.py` 주석: "1ho 2026-12-08: 끊겨도 이어서 학습하도록 epoch의 1/3(65 step)마다 저장하고 9개를 모두 남긴다" |
| 학습 행 수 | 1,658 | 1,554. 페르소나 배정은 claim_checker 104행, 나머지 7종 207~208행 | 104행 제외: claim_checker 103행 + 입력 3,584토큰 초과 1행 (3절) |
| 완료 step | 학습이 끝난 상태 | 584 / 585 step (epoch 2.9987) | `checkpoint-520`에서 재개한 뒤 마지막 1 step이 빠졌다(4절) |
| dev 시험지 evidence | 정답 지문만 | 정답 지문 + 방해 지문 1~3 (`raft_dev_sheet.jsonl`, 3절) | 원호님 tv2 dev 평가와 같은 시험지다(원호님 스펙 2절) |
| 판정 | 공통 20문항 사람 합의 + 팀 기존 방식 | AI 블라인드 1차만 (사람 검수 미반영) | 사람 검수가 없다. 5절 개선·악화, 오답 원인, 공통 20문항은 미측정 |

## 3. 데이터 만들기

| 항목 | 기록 |
| --- | --- |
| 코드 | 데이터 생성 코드 경로는 원호님 개인 저장소(`ho-yu/demo` `raft/`)로 추정되며 확인 못 함. 학습 `train_raft_sft_tv2_backup.py` (노트북 `colab_tv2_backup.ipynb`) |
| train | `tone_tv2_backup_train.jsonl` 1,554/1,658행, sha256 `5e031be9c822da7c72448e7bbedd8b4401cf8f1a7824f4595bb71bc327d12ff2`. 입력 토큰 p50 1,361 · 평균 1,463 · 최대 3,481. 정답(loss) 토큰 평균 50 · 최대 82 |
| manifest | `tone_tv2_backup_manifest.json` sha256 `cd2cbf01…` · 학습 내용 sha256 `ac3f5bf4…` |
| 정답 재작성 | 채점 6종 1,243행 Codex 재작성, dry_joker 207 + claim_checker 104 = 311행 tv2 정답 그대로. writer_guide `8e323c5f…`, check_tv2 `219ddc4c…`. 검사 통과 수는 확인 필요. manifest에 `fail_scored: "stop"` 설정이 있다. 통과 수 자체는 manifest와 로그에 없다 |
| 만들 수 없는 문항 | 104행. ① claim_checker 103행: 같은 문서에 다른 지문이 없어 다른 지문을 인용해 반박하는 정답을 만들 수 없음 (사유 코드 `claim_checker:no_other_passage_in_t2`) ② 입력 3,584토큰 초과 1행(자르지 않고 뺌). 출처: `member3-raft-tv2_backup_log.jsonl`의 data 단계, `tone_tv2_backup_manifest.json`의 `excluded` |
| dev 시험지 | `raft_dev_sheet.jsonl` 315행(채점 237), sha256 `31749989f5a0814b818bb6e155d35fac2bc1bfc86a32665a39c9279e55d76aeb`. 드라이브 `01_KANT_LLM/프로젝트/04/test/`. evidence는 문항당 2~4개(정답 지문 + 방해 지문 1~3). 채점 237문항 기준 2개 80 · 3개 87 · 4개 70 |
| test 시험지 | 열지 않음 |
| dev loss 파일 | `dev_loss_tone_v2.jsonl` (원호님 tv2 정답 loss 파일, sha256 `81478b51c760f4a7a29daaeefab5f987cd5613c03113fee4c7e5462bba939af9`). 채점 대상 237문항, 정답 토큰 11,564개 |
| 다시 돌리면 달라지는 산출물 | Codex가 쓴 정답 → 위 train 파일 sha256으로 보관. dev 답변 파일 3개 → 5절 sha256 |

## 4. 학습과 dev 튜닝

| 실행 | 드라이브 폴더 | 바꾼 값 (방법 고유) | 완료 step | 마지막 train loss | dev 동시 통과 /237 (AI 블라인드 1차) | 선택 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| tv2_backup e1 | `member3-raft-tv2_backup/checkpoint-195` | r1 + community + same_doc + 채점 6종 정답 Codex 재작성, 3 epoch | 195 (중간 체크포인트) | 1.026 ¹ | 187 | 참고만 |
| tv2_backup e2 | `member3-raft-tv2_backup/checkpoint-390` | 같음 | 390 (중간 체크포인트) | 0.6297 | 171 | 참고만 |
| **tv2_backup s584** | `member3-raft-tv2_backup/adapter` | 같음 | **584 / 585** | **0.2226** ² | **173** | **공식 값** |

loss는 10 step마다 기록됐다(드라이브 `train_log.json`). 에폭 평균은 1.249 / 0.710 / 0.312다.
¹ 195 step은 기록 시점이 아니라 190 step 값이다.
² 마지막 기록값(580 step). Trainer 요약값 0.0238은 `checkpoint-520`에서 재개한 뒤 계산돼 실제보다 작을 수 있어 쓰지 않는다.

| 항목 | 기록 |
| --- | --- |
| 학습 진행 | 완료 step 584 / max 585, epoch 2.9987. 학습 세션은 세 번이다: 2026-12-08 03:45 UTC 시작 → 05:18 재개(`checkpoint-65`만 있었음) → 10:07 재개(`checkpoint-520`까지 있었음). 마지막 세션의 학습 구간은 10:10~10:41 UTC (1,856초). Colab 런타임이 끊겨 재개했고, 끊긴 원인은 로그에 없다. 네트워크 끊김 또는 Colab 유휴 시간 초과로 추정한다(기록 없음). 마지막 1 step이 빠진 이유는 재개 후 마지막 누적 업데이트가 빠진 것으로 추정한다(코드 경로를 보고 한 추론이고 직접 관측은 아님) |
| 선택한 실행과 이유 | 584 step (최종 어댑터). 195 step이 dev에서 가장 낫지만, 공통 규칙 "최종 어댑터는 학습이 끝난 상태, 중간 체크포인트를 골라 쓰지 않음"에 따라 공식 값은 584 step이고 195·390 step은 참고로만 적는다 |
| 어댑터 sha256 | 최종 `adapter`(584) `2f0b8ed297c5c08c02eaccba9d629162f64b0ce168891439dec83e3cb669e1e2` (256,976,504 bytes) · e1(195) `62ff7e62fa2a…` · e2(390) `f1db52420a5a…` |
| 공유한 adapter 경로 | `MyDrive/dead-community/sft/member3-raft-tv2_backup/adapter`. 공유하지 않음. 드라이브 폴더 `dead-community/sft/member3-raft-tv2_backup/`은 소유자 김창동만 접근할 수 있고 일반 액세스는 '제한됨'이다(2026-12-09 확인). Hub에도 올리지 않았다 |
| 학습 확인 | ☑ 학습 예시는 유원호가 학습 전에 읽었다(김창동 전달. 읽은 행 수는 확인 필요). ☑ step 584까지 진행, 마지막 loss 0.2226으로 유한 ☑ 새 Colab 런타임에서 세 어댑터를 불러와 재현 통과: `train:2612` 문항 기준 입력 1,767토큰, input_ids sha256 `d01b4b46aa9f7145` 일치, 출력 토큰 수(195 / 390 / 584 = 49 / 59 / 52)와 답변이 글자 단위로 일치 |

## 5. 공통 채점 결과

평가 조건:

| 항목 | dev 315 | test 100 |
| --- | --- | --- |
| 실행 시각 | 2026-12-09 KST · 584 step 09:18~09:50 · 195 step 09:50~10:22 · 390 step 11:09~11:41 (10:23에 시작한 첫 시도는 런타임이 끊겨 다시 실행) · 정답 loss 11:47~12:20 | 열지 않음 |
| 시험지 sha256 확인 | `raft_dev_sheet.jsonl` `31749989…` (3절) | 열지 않음 |
| 지시문·배정표 sha256 확인 | 실행 기록에 남은 값: `prompts/community.yaml` `367d451d138b46f381adc6c92cbfaba9cb4d729bb4d71649768e951eeea309f1` (2절 v5 값과 같음) · `dev/community-personas.jsonl` `17cdd7662d85fa825d1b718e499e93f5dccbeb8c21de6a3134b07e5a2ad47fa1` · 팀 코드 커밋 `35d16c93772ccb0e4fba1ac932bac89a37bf9c08` | 열지 않음 |
| GPU · 패키지 버전 | NVIDIA L4 · torch 2.8.0 · transformers 4.56.2 · unsloth 2025.10.12 · unsloth_zoo 2025.10.13 · peft 0.17.1 · bitsandbytes 0.48.1 · accelerate 1.10.1 (출처 `dev-tv2_backup_e2.run.json`) | 열지 않음 |
| 모델별 어댑터 경로 | s584 `member3-raft-tv2_backup/adapter` (`2f0b8ed2…`) · e1 `checkpoint-195` (`62ff7e62fa2a…`) · e2 `checkpoint-390` (`f1db52420a5a…`) · 기존 tv2는 새로 생성하지 않고 기존 답 `dead-community/eval/member3-raft/tv2/dev/dev-tv2.jsonl` (sha256 `28192fea3dc5832d3965e0f13f4a51f2be2cbc1e10f1fdfce7085e81435cf507`, 315행, 원호님 `results_compare.md`의 "28192fea · 315"와 같음)을 판정 | 열지 않음 |
| 응답·판정 파일 | 답변 `MyDrive/dead-community/eval/member3-raft/tv2_backup/dev_{s584,e1,e2}/`, sha256 앞 8자리 s584 `67183891` · e1 `bf9f4aad` · e2 `4afad30f`. 판정 [`RAFT-tv2_backup-dev-AI1차판정.jsonl`](RAFT-tv2_backup-dev-AI1차판정.jsonl) (1,575행, sha256 `ba6b123c33950debd3a750f04a50cb842e25699510530358a90c695425d7dd18`. 열: id, persona, scored, model, judge_round, answer, reference, accuracy, grounding, tone, reason, flag) | 열지 않음 |
| 판정 상태 (1차 / 사람 확정) | AI 블라인드 1차. Aside 서브에이전트(Claude Opus 계열) 8묶음 × 2회차, 팀 `JUDGE_INSTRUCTIONS`·`TONE_RUBRIC` 기준, 모델명을 가리고 답 순서를 섞었다. 사람 검수는 반영하지 않았다 | 열지 않음 |
| 누락 · 중복 · 빈 답 · 실행 실패 | 모델마다 315/315 생성 · 빈 답 0 · 출력 한도 도달 0 · 실행 실패 0 | 열지 않음 |

4개 모델 결과 (★ = 이번 평가의 공식 값). 정확성·입력 근거·동시 통과는 채점 대상 237, 말투는 전체 315 기준이다. 정답 loss는 모든 행이 `dev_loss_tone_v2.jsonl`(sha256 `81478b51…`) 채점 대상 237문항, 정답 토큰 11,564개로 잰 값이다 ⁵. 이번 행의 입력 근거 미충족은 237 − 입력 근거로 계산했다:

| 시험지 | 모델 | 정확성 | 입력 근거 | 두 기준 동시 통과 | 입력 근거 미충족 | 말투 | 정답 loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | 기본 모델 ³ | 191/237 | 164/237 | 147/237 | 73 | 0/315 | 3.1337 |
| dev | 팀원 1 · RFT r3 ⁴ | 218/237 | 228/237 | 214/237 | 9 | 304/315 | 1.9512 |
| dev | 팀원 2 · 문장 단위 정답 ⁴ | 206/237 | 233/237 | 206/237 | 4 | 1/315 | 2.5977 |
| dev | 팀원 3 · RAFT 기존 tv2 (이번 2회 채점) | 204~207/237 | 215/237 | 191~195/237 | 22 | 312/315 | 0.7572 ⁶ |
| dev | 팀원 3 · tv2_backup 195 step (참고) | 216/237 | 205/237 | 187/237 | 32 | 212/315 | 1.5785 |
| dev | 팀원 3 · tv2_backup 390 step (참고) | 205/237 | 193/237 | 171/237 | 44 | 241/315 | 1.7006 |
| dev | ★ 팀원 3 · tv2_backup 584 step (공식) | 210/237 | 189/237 | 173/237 | 48 | 232/315 | 2.2502 |
| test | (4개 모델 모두) | 열지 않음 | | | | | — |

³ **이번 측정이 아니다.** [원호님 스펙](../../wonho/261207-raft-tv2/research-spec-v2.md) 5절 dev 4개 모델 표에서 옮긴 값이다(같은 시험지 `raft_dev_sheet.jsonl`, AI 판정에 애매한 15문항 사람 검수 포함).
⁴ **이번 측정이 아니다.** 원호님 스펙 5절 dev 4개 모델 표에서 옮긴 값이다(같은 시험지, AI 1차). 이번 채점과 판정 회차가 달라 같은 줄에서 바로 비교하지 않는다.
⁵ 이 파일의 정답은 tv2 방식 커뮤니티체다. tv2 방식 정답에 얼마나 익숙한지를 보는 값이고 방법 우열이 아니다. tv2_backup은 채점 6종 정답을 다시 썼기 때문에 불리하게 나온다.
⁶ 원호님 스펙 5절 측정값(tv2 어댑터, 같은 파일·같은 237문항·같은 11,564토큰). 기본·RFT r3·문장 단위 loss도 같은 표에서 옮겼다.

- 기존 tv2 범위 표기(204~207, 191~195)는 같은 tv2 답을 1회차와 2회차에 따로 채점한 결과다. 두 번의 판정은 동시 통과 231/237, 말투 315/315 문항에서 일치했다.
- 원호님 스펙의 tv2 기록(dev 동시 통과 193, 말투 304)과 이번 tv2 채점은 동시 통과 기준으로 거의 같다. 말투는 304와 312로 차이가 있다.
- 315문항 전체 정답 loss (참고): 195 step 1.4920 · 390 step 1.5773 · 584 step 2.0636.

기본 모델 대비 (채점 대상 문항의 두 기준 동시 통과 기준):

| 시험지 | 모델 | 개선 (기본 X → O) | 유지 (둘 다 O) | 유지 (둘 다 X) | 악화 (기본 O → X) |
| --- | --- | ---: | ---: | ---: | ---: |
| dev | tv2_backup 584 step | 미측정 | 미측정 | 미측정 | 미측정 |
| test | — | 열지 않음 | | | |

미측정 이유: 이번 평가에 기본 모델 답이 없고 사람 검수도 없다. 위 기본 모델 행은 원호님 스펙 인용값이라 문항 단위 대조에 쓰지 않았다.

오답 원인 (두 기준 동시 통과를 못 한 문항):

| 시험지 | 모델 | 검색 근거 부족 (지문에 답 없음) | 근거 누락 (길이 제한으로 잘림) | 근거 해석 오류 (지문에 있는데 틀림) |
| --- | --- | ---: | ---: | ---: |
| dev | tv2_backup 584 step | 미측정 | 미측정 | 미측정 |
| test | — | 열지 않음 | | |

미측정 이유: 기본 모델 답과 사람 검수가 없다. 참고로 출력 한도 도달은 0이다.

판정 절차:

| 항목 | 기록 |
| --- | --- |
| 공통 20문항 | 미측정. 사람 검수가 없다 |
| 나머지 문항 | Aside 서브에이전트(Claude Opus 계열) AI 블라인드 1차, 8묶음 × 2회차. 1회차 tv2·195·584 step 답 945개, 2회차 tv2·390 step 답 630개. 모델명을 가리고 답 순서를 섞었다. tv2는 두 회차에 모두 넣어 판정 일관성을 확인했다 |
| 말투 | `TONE_RUBRIC` 기준 AI 블라인드 1차, 전체 315문항 |
| 문항별 판정 파일 | [`RAFT-tv2_backup-dev-AI1차판정.jsonl`](RAFT-tv2_backup-dev-AI1차판정.jsonl) (이 폴더, 1,575행, sha256 `ba6b123c…`). 모델·회차별로 집계하면 4모델 표의 정확성·입력 근거·동시 통과·말투 값과 같다 |

## 6. 눈에 띄는 문항

AI 블라인드 1차 판정에서 반복해 보인 패턴이다.

| 구분 | 주요 패턴 |
| --- | --- |
| 말투 X | thread_keeper가 원래 질문으로 돌아가지 않음 · source_regular가 출처 핵심 단어를 짚지 않음 · short_anon이 한 줄 결론보다 길어짐 |
| 입력 근거 X | 지문에 없는 이유·결과를 덧붙임 · 추정을 사실처럼 단정함 |

기본 모델 답이 없어 양식의 '기본 모델 답' 열을 **'기존 tv2 답'**으로 바꿨다. 괄호 안 판정은 정확성 / 입력 근거 / 말투 순이다.

| 시험지 | 문항 ID | 페르소나 | 모델 | 기존 tv2 답 | 이 모델 답 | 원문 근거 문장 | 관찰 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev | train:8587 | thread_keeper | tv2_backup 584 | (O/O/O) 님들 질문은 부처·기관이 뭘 해야 하는 거였음. 관련 법·제도의 개선을 검토하는 등 적극 협조하라는 거 [S2] | (O/O/X) 관련 부처·기관이 하는 역할은 ‘검토’야. 철도 유휴부지 활용에 필요한 관련 법·제도의 개선을 검토해 달라는 거지 [S2] | S2 "관련 부처와 기관들은 철도 유휴부지 활용도 제고를 위해 관련 법·제도의 개선을 검토하는 등 적극 협조할 필요가 있다." | 말투 악화. 내용은 맞지만 원래 질문으로 돌리는 행동이 없다 |
| dev | train:37967 | short_anon | tv2_backup 584 | (O/O/O) 소셜미디어를 통해 자원 활동이나 자발적 정치자금 기부 이끌어낸 거임, 개간단 [S1] | (O/X/O) 소셜미디어를 통해 후보를 응원하는 유권자의 기부까지 모은 거야. ‘응원’이랑 ‘기부’가 ㅈㄴ 밀접하게 나옴ㅋㅋ [S1] | S1 "다양한 소셜미디어를 통해 유권자의 자원 활동이나 자발적 정치자금 기부를 이끌어 내는 등" | 근거 악화. 지문에 없는 '응원' 해설을 덧붙였다 |
| dev | train:48666 | short_anon | tv2_backup 584 | (O/O/O) 결론: 입안된 위원회안은 법제사법위원회의 체계·자구심사를 거쳐 위원장 명의로 의장에게 제출됨, 개간단 [S1] | (O/X/O) 법제사법위원회의 체계·자구심사를 거쳐 위원장 명의로 의장에게 내. 위원회에서 의장한테 직접 보낸다는 건 ㄴㄴ. [S1] | S1 "입안된 위원회안은 법제사법위원회의 체계·자구심사를 거쳐 위원장 명의로 의장에게 제출하게 된다." | 근거 악화. 덧붙인 문장이 다른 지문(S2) 내용과 어긋난다 |
| dev | train:37833 | curious_newbie | tv2_backup 390 | (O/O/O) 잠깐 이거 헷갈림ㅋㅋ ‘SNS 프렌들리’ 전략을 내세우며 소셜미디어를 즐겨 쓰는 화이트 칼라 계층과 젊은 세대를 집중 공략해서 당선됐다는 거, 걍 SNS로 유권자 붙였다는 거임? [S2] | (O/X/O) ‘SNS 프렌들리’ 전략을 내세우며 소셜미디어를 즐겨 쓰는 화이트 칼라 계층과 젊은 세대를 집중 공략했대. SNS를 걍 쓰는 사람까지 공략한 셈이네. [S2] | S2 "박원순 후보가 ‘SNS 프렌들리’ 전략을 내세우며 소셜미디어를 즐겨 쓰는 화이트 칼라 계층과 젊은 세대를 집중 공략하여 서울시장에 당선되면서부터이다." | 근거 악화. 되묻기가 사라지고 지문과 다른 해설이 붙었다 |
| dev | train:37820 | curious_newbie | tv2_backup 584 | (X/O/O) 디지털 유권자들이 실시간 소통 가능해졌다는 게 걍 SNS 같은 거로 빠르게 얘기 나눌 수 있다는 거임? [S4] | (O/O/O) 고도로 발달한 각종 IT기기와 다양한 소셜미디어를 통해 서로 실시간으로 연결된대. 디지털 유권자끼리 흔히 말하는 SNS 같은 거구나. [S4] | S4 "고도로 발달한 각종 IT기기와 다양한 소셜미디어를 통해 디지털 유권자(digital voters)들 간에 실시간 소통과 네트워킹이 가능해지면서" | 개선. 정답 구절을 그대로 담아 정확성이 올랐다 |

## 7. 재현과 변경 기록

**결론**

| 항목 | 내용 |
| --- | --- |
| 판단 | 세 체크포인트(195 · 390 · 584 step) 모두 기존 tv2보다 동시 통과와 말투가 낮다(AI 블라인드 1차). 584 step(공식)은 동시 통과 173 · 말투 232로, 기존 tv2 191~195 · 312보다 낮다 |
| 권고 | tv2_backup으로 교체하지 않고, 현재 서비스 모델(`jeongro-sft01`, 커밋 `6b50826ce61b`)을 유지한다 |
| 관찰 | step이 늘수록 채점 237문항 정답 loss가 오른다(1.5785 → 1.7006 → 2.2502). 동시 통과는 187 → 171 → 173, 말투는 212 → 241 → 232로 한 방향은 아니지만 모두 기존 tv2(191~195 · 312)보다 낮다. 195 step이 동시 통과·정확성·loss에서 가장 낫지만 공통 규칙에 따라 공식 값은 584 step이고, 195 step은 참고값이다. 원인은 아래 에폭별 분석 |
| 다음에 해볼 것 | tv2 정답의 페르소나 행동을 유지하고 사실만 고친 정답으로 1 epoch(공통 조건) 학습 |

**에폭별 분석**

| 지표 | 195 step | 390 step | 584 step | 참고: tv2 (1 epoch) |
| --- | ---: | ---: | ---: | ---: |
| train loss (에폭 끝) | 1.03 | 0.63 | 0.22 | 0.698 |
| dev loss · 정답을 다시 쓰지 않은 비채점 78문항 (2,975토큰) | 1.156 | 1.098 | 1.338 | — |
| dev loss · 채점 237문항 | 1.5785 | 1.7006 | 2.2502 | 0.7572 |
| 답에서 지문에 없는 표현 비율 (한글 3글자 조각 기준 근사) | 34% | 42% | 43% | 34% |
| 정답 구절이 그대로 들어간 답 /237 | 151 | 122 | 124 | 156 |

- **과적합이다.** train loss는 에폭 안에서는 거의 평평하고(100 step 1.08 → 190 step 1.03) 에폭 경계에서만 크게 떨어진다(190 step 1.03 → 210 step 0.75, 390 step 0.63 → 400 step 0.40). 같은 데이터를 다시 볼 때만 loss가 내려가는 모양이다. 390 → 584 step 사이에는 dev loss가 비채점 78문항(1.098 → 1.338)과 채점 237문항(1.7006 → 2.2502) 모두 올랐다.
  - 문항별로 보면 채점 237문항은 390 → 584 step 사이 237문항 모두 loss가 올랐다(문항 단순 평균 +0.555, 가장 적게 오른 문항 +0.05). 195 → 390 step은 201문항이 오르고 36문항이 내렸고(평균 +0.130), 195 → 584 step은 236문항이 오르고 1문항이 내렸다(평균 +0.684).
  - 비채점 78문항은 195 → 390 step에 30문항이 오르고 48문항이 내렸고, 390 → 584 step에 75문항이 오르고 3문항이 내렸다.
  - 출처: 드라이브 평가 결과 `dev-tone_v2-tv2_backup_{e1,e2,s584}.json`의 `question_losses`(문항별 loss). 평균 변화는 문항 단순 평균이고 위 표의 loss는 토큰 가중 평균이라, 표 값의 차이와 조금 다르다.
- **최적화가 멈춘 것은 아니다.** train loss는 0.22까지 계속 내려갔다.
- **말투 하락은 에폭보다 학습 정답에서 온 것으로 보인다.** 다시 쓴 정답에서 페르소나 행동이 크게 줄었다(키워드로 센 근사치, tv2 정답 → tv2_backup 정답): thread_keeper 원래 질문으로 돌림 90% → 3% · curious_newbie 되묻기 97% → 9% · short_anon 한 문장 68% → 1% · source_regular 인용 표시 98% → 51% · notice_regular 읽을 곳 짚기 96% → 76%. 페르소나별 dev 말투 통과는 아래와 같다.

| 페르소나 (문항 수) | tv2 | 195 step | 390 step | 584 step |
| --- | ---: | ---: | ---: | ---: |
| thread_keeper (39) | 39 | 5 | 6 | 4 |
| source_regular (40) | 40 | 12 | 18 | 15 |
| short_anon (40) | 40 | 26 | 27 | 28 |
| notice_regular (40) | 40 | 25 | 39 | 38 |
| lurker (39) | 39 | 32 | 36 | 33 |
| curious_newbie (39) | 38 | 36 | 38 | 37 |

- **입력 근거 하락은 해설이 붙은 학습 정답과 에폭이 겹친 결과로 보인다.** 학습 정답의 지문 밖 표현 비율은 tv2 39%, tv2_backup 48%다(채점 6종 1,243행, 같은 근사). 에폭이 늘수록 답에 해설이 붙어 입력 근거가 205 → 193 → 189로 내려갔다.
- **답이 좋아지기보다 뒤섞였다.** 195 → 390 step 사이 동시 통과가 O → X로 바뀐 문항이 41, X → O가 25다. 세 체크포인트 중 한 번이라도 통과한 문항은 225, 세 번 모두 통과한 문항은 120이다. 같은 tv2 답을 두 번 채점했을 때 바뀐 문항은 6이라, 체크포인트 사이의 흔들림이 판정 흔들림보다 크다.
- **195 step은 1 epoch 학습 완료본과 다르다.** 3 epoch 일정의 중간이라 학습률이 최대치의 약 69%인 시점이다. 1 epoch 학습의 결과로 읽지 않는다.
- **한계.** tv2_backup 방식의 dev 정답 파일이 없어, 같은 방식 정답 기준의 dev loss는 정답을 다시 쓰지 않은 비채점 78문항으로만 봤다. 판정은 AI 1차다.

**재현 명령**

```bash
# 학습 (출처: colab_tv2_backup.ipynb 학습 셀)
# <단계>는 guard → check-data → load → render → lora → train → summary 순으로 한 번씩 실행한다
python -u train_raft_sft_tv2_backup.py --config runs/tv2_backup.json --base-config runs/run01.json \
  --data tone_tv2_backup_train.jsonl --manifest tone_tv2_backup_manifest.json \
  --run-dir <드라이브>/dead-community/sft/member3-raft-tv2_backup --stage <단계>

# dev 답 생성 (s584 · e1 · e2 각각)
python -u -m research.evaluation.evaluation generate --split dev \
  --sheet <raft_dev_sheet.jsonl> --sheet-sha256 <값> \
  --model <라벨> --answers <출력.jsonl> --adapter <어댑터 폴더>

# 정답 loss
python -u -m research.evaluation.evaluation loss --split dev \
  --sheet <dev_loss_tone_v2.jsonl> --sheet-sha256 <값> \
  --model <라벨> --adapter <어댑터 폴더> --output <결과.json>
```

순서: 학습(세션 3회, `checkpoint-520`에서 재개해 584 step 종료) → 새 Colab 런타임에서 세 어댑터 재현 확인(`train:2612`) → dev 315 답 생성 → AI 블라인드 1차 판정(기존 tv2 답 포함, 2회차) → 정답 loss.

실행 후 설계가 바뀌면 원래 계획을 지우지 않고 아래 표에 더한다.

| 날짜 | 바꾼 것 | 이유 | 영향받는 비교 | 재실행 여부 |
| --- | --- | --- | --- | --- |
| 2026-12-08 | 저장을 65 step마다, 9개 모두 남기도록 바꿈 | 끊겨도 이어서 학습하도록(1ho, 학습 코드 주석) | 체크포인트 195·390이 남아 참고 평가가 가능해짐 | — |
| 2026-12-08 | 05:18 UTC `checkpoint-65`에서, 10:07 UTC `checkpoint-520`에서 재개해 584 step에서 종료 (max 585) | Colab 런타임이 끊김(원인은 로그에 없음. 네트워크 끊김 또는 Colab 유휴 시간 초과로 추정, 기록 없음). 마지막 1 step 누락은 재개 후 마지막 누적 업데이트 누락으로 추정(직접 관측 아님) | 최종 어댑터가 584 / 585 step 상태 | 아니오 |
| 2026-12-09 | 재학습 없이 584 step 어댑터를 그대로 평가하기로 결정 | 1 step 차이라 다시 학습하지 않고, 실제 step(584)을 밝혀 평가하기로 김창동이 정함 | 5절 dev 비교 전체 | 아니오 |
| 2026-12-09 | 390 step dev 답 생성을 다시 실행 | 10:23 KST에 시작한 첫 시도에서 런타임이 끊김 | 390 step 답 (11:09~11:41 KST 재실행분 사용) | 예 |
| 2026-12-09 | 이 문서를 사후 정리로 작성 | 설계 커밋 없이 학습·평가가 먼저 진행됨 | 전체 | — |
