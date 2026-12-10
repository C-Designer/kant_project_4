# 연구 스펙 · 팀원 1 · RFT

3인 SFT 비교에서 팀원 1이 맡은 RFT의 연구 스펙이다. [템플릿](../../_template/research-spec.md)을 복사해 채웠다. 1~3절은 실행 전 설계이고(설계 커밋), 4~7절은 실행하면서 채운다.

흐름: ① dev로 튜닝해 최고 설정 1개 선정 → ② dev에서 4개 모델 비교 → ③ test에서 같은 4개 모델을 한 번씩 평가 → ④ 결과를 직접 확인해 최종 모델 1개 선정

평가는 dev·test 모두 서비스 지시문 `prompts/community.yaml` v5와 페르소나 8종으로 한다(2026-12-04 결정). r1 학습 데이터에는 이 지시문을 쓰지 않았고, r2부터 v5 지시문과 페르소나 말투로 바꿔 학습했다(7절 변경 기록).

| 항목 | 내용 |
| --- | --- |
| 담당 | 이용석 · 팀원 1 |
| 방법 | RFT(Rejection Fine-Tuning). 기본 모델이 직접 쓴 답 중 검사를 통과한 답으로 학습 정답을 바꾼다 |
| 실험 ID | `yongseok/261204-rft` (Hub 브랜치·Langfuse 태그·비교표에 같은 이름) |
| 드라이브 폴더 | `MyDrive/dead-community/sft/member1-rft-r<실행번호>/` · 최종 선택 `member1-rft-r3` |
| 설계 커밋 | `8a48b28` (r1 설계. r2·r3 데이터 코드는 `b74d939`) |
| 상태 | dev 튜닝 완료(r3 선택) · test 100 평가 대기 |

## 1. 가설과 방법 (실행 전)

| 항목 | 내용 |
| --- | --- |
| 가설 | 첫 SFT(짧은 발췌 정답, 중앙값 16자)는 이전 설정 dev에서 입력 근거가 283 → 307로 늘었지만 정확성은 296 → 283으로 줄었다. 답이 짧아져 핵심을 빠뜨렸기 때문이다. 기본 모델이 직접 쓴 답 중 필터를 통과한 문장형 답으로 정답을 바꾸면 입력 근거는 지키면서 핵심 누락이 줄어, 기본 모델보다 dev 두 기준 동시 통과 수가 늘고 입력 근거 미충족은 늘지 않을 것으로 본다 |
| 학습 데이터를 만드는 방법 | 지시문은 `prompts/qa.yaml`이다(학습에는 community.yaml을 쓰지 않는다). 입력은 정답 지문 1개이고 자르지 않는다. 정답은 같은 입력으로 기본 모델 Endpoint(`qwen3-14b-base`)에서 후보 4개를 뽑아, 필터를 통과한 후보 중 1개로 바꾼다. 통과 후보가 여럿이면 해석 표현 없음 → 입력 근거 비율 높음 → 짧음 순으로 고른다. 4개가 모두 떨어지면 기존 정답 구절을 그대로 쓴다 |
| 방법 고유 파라미터 | 후보 4개/문항(기본 모델 dev 답의 필터 통과율이 62%라 4개면 대부분 1개 이상 통과) · 샘플링 temperature 0.7 · top_p 0.8 · top_k 20(Qwen3 비사고 모드 권장값) · 출력 ≤ 512 · seed `42:<문항 ID>`. 필터(`rft_filter.py`): 참조 답 bigram 80% 이상 포함 · 문장마다 입력 bigram 60% 이상 · 답의 숫자는 모두 입력에 있음 · 답이 있는데 '찾을 수 없다'고 하지 않음 · 300자 이하 · 잘림·반복·사고 태그 없음 · 입력에 없는 한자·가나 없음. 기준은 기본 모델 dev 315 답(팀 확정 판정)으로 맞췄다: 통과 195개 중 187개(95.9%)가 두 기준 동시 통과. 학습 전에 표본 50개를 사람이 확인하고, 동시 통과가 90% 아래면 필터를 다시 맞춘다 |
| 실행 횟수 | 3회(r1~r3). 튜닝은 각자 자유로 정해서 횟수는 맞추지 않음 |
| dev 최고 설정 선정 기준 | dev 채점 대상 237문항의 두 기준 동시 통과 수, 동률이면 입력 근거 미충족이 적은 실행 |

가공 전후 예시 2개:

| train ID | 질문 | 입력 지문 구성 | 원래 정답 구절 | 바꾼 학습 정답 |
| --- | --- | --- | --- | --- |
| train:48680 (dev) | 전문위원의 수정의견을 담은 검토보고서는 어떤 절차를 거쳐 위원들에게 공개해 | 정답 지문 1개 | 법률안의 위원회 상정일 48시간 전까지 소속위원들에게 배부 | 전문위원의 수정의견을 담은 검토보고서는 법률안의 위원회 상정일 48시간 전까지 소속위원들에게 배부하여 위원들이 그 내용을 사전에 알 수 있도록 하고 있다. |
| train:8807 (dev) | 건축법 부분개정법률안의 핵심은 건축 행정 전반의 일을 어떻게 처리하자는 거야 | 정답 지문 1개 | 지역건축센터의 설치를 의무화 | 건축법 부분개정법률안의 핵심은 지역건축센터의 설치를 의무화함으로써 건축행정 정보제공 및 심사·점검·검사 등의 관리·감독 업무를 수행하자는 것입니다. |

아직 후보를 뽑기 전이라 dev 문항에서 기본 모델 답이 필터와 사람 판정을 모두 통과한 예로 보였다(dev 문항은 학습에 쓰지 않는다). 시험 실행 40문항 뒤 train 문항 예시로 바꾼다.

## 2. 공통 조건 (세 명 동일)

2026-12-04 공통 파라미터 최종본 기준이고, 바꾼 점은 두 가지다. test를 100문항으로 바꿨고, 각자 정하던 평가 지시문을 서비스 지시문 `prompts/community.yaml` v5로 통일했다. 값은 학습·평가 코드에 직접 적는다(패키지 기본값에 기대지 않는다). 저장소 `config/generation.yaml`은 아직 입력 1,792·출력 256이다. 반영 여부는 팀이 정하고, 이 비교에는 아래 값을 쓴다.

- [ ] 아래 값을 모두 그대로 썼다. 다르게 쓴 값이 있으면 이 절 맨 아래 표에 적는다.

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
| 학습 지시문 | 각자 방식(1절에 적는다). `community.yaml`은 학습 데이터에 쓰지 않는다 |
| 저장 | 체크포인트 50 step마다 최근 3개 · loss 10 step마다 · 학습 중 평가 안 함 · 최종 어댑터는 학습이 끝난 상태(중간 체크포인트를 골라 쓰지 않음) · 폴더에 `adapter/`, `checkpoints/`, `train_log.json`, `config.json`(공통값과 방법 고유 값을 함께 적음) |
| 공유 | 최종 선택한 실행의 `adapter/`를 다른 두 명에게 보기 권한으로 공유. Hub에는 최종 선정 모델 1개만 올린다 |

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

**다르게 쓴 값**

| 항목 | 공통값 | 쓴 값 | 이유 |
| --- | --- | --- | --- |
| train 행 수 (r3) | 1,658행 | 1,865행. 1,658문항은 같고 철민(`claim_checker`) 207행만 2번 넣음(ID `train:123#2`) | 철민이 정답을 흘리는 문제(r2 dev 9/39)를 줄이려고. dev 결과 10/39로 효과 없음 |
| step (r3) | 약 207 | 234 | 위 행 수 증가 때문. 다른 학습 값은 같음 |
| 학습 지시문 (r2·r3) | 각자 방식 | `community.yaml` v5 + 페르소나 8종(평가와 같은 배정 방식) | 2026-12-06 팀 변경으로 허용. 7절 |

## 3. 데이터 만들기

| 항목 | 기록 |
| --- | --- |
| 코드 | `research/experiments/yongseok/261204-rft/`: `build_inputs.py` → `sample_candidates.py` → `build_train.py` → `train_rft.py`(Colab은 `train_rft_colab.ipynb`). 커밋 `8a48b283d30fc85eacc54d42476a5b0ad1592a93`. 실행 명령은 7절 |
| train | 만든 문항 1,658/1,658(후보 통과 1,193 · 기존 정답 465, `train-summary.json`의 `train_from_candidates`·`train_from_reference`) · `outputs/rft/train.jsonl` · sha256 `6ef14350ff063a2108a08e72bbf42345ac53de2a1470a7860ca9239c739d4525` · 후보 sha256 `ee5a7ec1b51388b5d36a464070198abfc2ecc100408796962ae4ab48a4d7ef9a` · 후보 답 중앙값 106자 · 답 최대 205토큰 · 입력 토큰 평균 543 · 최대 1,472(`build_inputs`, 2026-12-05) |
| 만들 수 없는 문항 | 입력 한도 초과 0(`build_inputs`). 후보 4개가 모두 떨어진 문항은 빼지 않고 기존 정답 구절로 학습한다(개수는 위 train 행). 길이 초과 0개만 학습에서 빼고 `outputs/rft/dropped.jsonl`에 이유와 함께 남긴다 |
| dev / test 시험지 | 정답 지문만 넣는다(`community_inputs` 기본 시험지). dev `dev-gold.jsonl` sha256 `77160923753eb5b82a94fa2abfb4b30916a63de1aff3ddf482de69a9a5c7d4db` · 입력 최대 1,843. test `final-gold.jsonl` sha256 `4f21d9356740a3a19804e6a194bf66ca68d55ccd36d4870b957f20dda68e7de5` · 입력 최대 2,124 |
| 다시 돌리면 달라지는 산출물 | 후보 답 `outputs/rft/candidates.jsonl`(temperature 0.7 샘플링)은 seed만으로 완전히 재현되지 않는다. 파일과 sha256(`train-summary.json`의 `candidates_sha256`)을 드라이브 실행 폴더에 함께 보관한다 |

## 4. 학습과 dev 튜닝

| 실행 | 드라이브 폴더 | 바꾼 값 (방법 고유) | 완료 step | 마지막 train loss | dev 선정 기준 값 | 선택 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| r1 | `member1-rft-r1` | 기본(1절 값) | 208 | 0.1262(평균) | 동시 통과 178/237(기본 모델 161, Opus 1차 판정) · dev 답 `evaluation/answers/dev-member1-rft-r1.jsonl` 315/315 · 빈 답 0 · 한도 도달 0 · sha256 `f12e239b118648677b4d31dbab80dd97656fe254095a199635775f1da17ba6e1` | |
| r2 | `member1-rft-r2` | 학습 입력을 v5 지시문·페르소나로 바꾸고, r1 정답을 페르소나 말투 댓글로 변환(전항록은 잡담, 철민은 다른 대목을 답처럼). train sha256 `aa7c4069…` | 208 | 1.0454(평균) · 시작 2.2509(step 10) | 동시 통과 220/237 · 말투 306/315 | |
| r3 | `member1-rft-r3` | r2 답에 정답 요소 누락·지문에 없는 인용 검사를 더해 28행 고침, 전항록 207행을 서로 다른 잡담으로 다시 씀, 철민 행 2번. train sha256 `9d84ab38…` | 234 | 1.0018(평균) · 시작 2.2304(step 10) | 동시 통과 215/237 · 말투 302/315 | ✓ |

r1은 기본 모델 161 기준의 첫 판정이고, r2·r3는 기본 모델 판정을 다시 본 뒤(기본 163) 같은 기준으로 판정했다.

| 항목 | 기록 |
| --- | --- |
| 선택한 실행과 이유 | r3. 동시 통과는 r2보다 5문항(약 2%p) 적지만 판정 흔들림 범위 안으로 봤다. r2는 전항록 39문항 답이 7종뿐이라 같은 농담이 반복됐고(서비스에서 바로 보이는 결함), r3는 37종으로 고쳐졌다. 정답 loss는 거의 같다(5절). r3에서 떨어진 문항은 답이 짧아지며 정답 요소 하나를 빠뜨린 경우(예: '의무화', 두 소송 형태 중 하나)다 |
| 공유한 adapter 경로 | `MyDrive/dead-community/sft/member1-rft-r3/adapter` (sha256 `c0d8ad41d45648bf0de515fdc03760c829ca9ce876f395419297330141253316`) |
| 학습 확인 | ☑ 대화 형식으로 바꾼 학습 예시를 다시 읽어 정답이 잘리지 않았다(답 최대 134토큰) ☑ step이 늘고 loss가 유한하다 ☑ 새 세션에서 어댑터를 불러와 답을 생성했다(dev 315/315) |

## 5. 공통 채점 결과

평가 조건:

| 항목 | dev 315 | test 100 |
| --- | --- | --- |
| 실행 시각 | r1 2026-12-05 19:19 · 기본 20:07 · r3 2026-12-07 15:44 (KST) | |
| 시험지 sha256 확인 | `77160923…` 일치 | |
| 지시문·배정표 sha256 확인 | 지시문 `367d451d…` · 배정표 `17cdd766…` | |
| GPU · 패키지 버전 | NVIDIA L4 · 스펙과 같음(`tally` 확인) | |
| 모델별 어댑터 경로 | r1 `sft/member1-rft-r1/adapter`(`a5417c3c…`) · r2 `…-r2/adapter`(`fc895761…`) · r3 `…-r3/adapter`(`c0d8ad41…`) · 기본 모델은 없음 | |
| 응답·판정 파일 | 드라이브 `evaluation/answers/dev-base.jsonl`(`0490bd2a…`) · `dev-member1-rft-r1.jsonl`(`f12e239b…`) · `dev-member1-rft-r3.jsonl`(`f1b26783…`) · 판정 `outputs/community-eval/review-dev/`(r1) · `review-dev-r2/` · `review-dev-r3/`(로컬, tally.md·compare.md 포함) | |
| 판정 상태 (1차 / 사람 확정) | r1: Opus 1차(정확성·입력 근거는 모델당 에이전트 3개 분담, 말투 3개 분담). 모델 간 통과가 갈린 61문항은 Opus 2차 대조: 122답 중 108 일치, 14 불일치(`recheck` 칸). 2차 판정을 쓰면 기본 160 · RFT 180. r3: Opus 1차. r2와 글자가 같은 답 13개는 r2 판정을 옮기고 나머지 302개를 r2 답·판정과 나란히 보며 판정했다. r2와 r3 판정이 갈린 문항을 다시 대조해 기준이 어긋난 r2 1문항(지문에 없는 인용)을 고쳤다(r2 221 → 220). 사람 확정 전 | |
| 누락 · 중복 · 빈 답 · 실행 실패 | 0 · 0 · 0 · 0 | |

4개 모델 결과 (내 시험지 기준, 내 모델 행에 ★). 정확성·입력 근거는 채점 대상(dev 237 · test 75), 말투는 전체 문항 기준:

| 시험지 | 모델 | 정확성 | 입력 근거 | 두 기준 동시 통과 | 입력 근거 미충족 | 말투 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| dev | 기본 모델 | 202/237 | 171/237 | 163/237 | 66 | 46/315 |
| dev | 팀원 1 · RFT r1 (참고, 기본 161 기준 판정) | 203/237 | 195/237 | 178/237 | 42 | 47/315 |
| dev | ★ 팀원 1 · RFT r3 (기본 163 기준 판정) | 219/237 | 228/237 | 215/237 | 9 | 302/315 |
| dev | 팀원 2 · 문장 단위 정답 | /237 | /237 | /237 | | /315 |
| dev | 팀원 3 · RAFT | /237 | /237 | /237 | | /315 |
| test | 기본 모델 | /75 | /75 | /75 | | /100 |
| test | 팀원 1 · RFT | /75 | /75 | /75 | | /100 |
| test | 팀원 2 · 문장 단위 정답 | /75 | /75 | /75 | | /100 |
| test | 팀원 3 · RAFT | /75 | /75 | /75 | | /100 |

기본 모델 행은 다시 본 판정(163)이다. r1 첫 판정 때는 169 · 161 · 68이었다.

정답 loss (dev 채점 대상 237문항, 정답 토큰 평균, `python -m research.evaluation.evaluation loss`):

| dev 파일 | sha256 | 기본 모델 | r2 | ★ r3 |
| --- | --- | ---: | ---: | ---: |
| 내 방법 `outputs/rft-r2/dev/dev-rft.jsonl` (v5 입력 + 말투 변환 정답) | `43a50c30…` | 2.8398 | 1.2662 | 1.2690 |
| 참고: 팀원 tone 파일 `dev_loss_tone_v2.jsonl` (팀원 공식 파일, 2026-12-07 교체) | `81478b51…` | 3.1337 | 1.9464 | 1.9512 |
| 참고: 팀원 jr 파일 | | | 0.7043 | 0.6549 |

참고: 이전 설정(QA 지시문 v0, 지정 원문, 입력 1,792·출력 256)에서 기본 모델 dev 315는 정확성 296 · 입력 근거 283 · 동시 통과 270(팀 확정)이었다. 지시문·페르소나·출력 한도가 달라서 이번 결과와 비교하지 않고, 기본 모델도 이번 조건으로 다시 잰다.

기본 모델 대비 (채점 대상 문항의 두 기준 동시 통과 기준):

| 시험지 | 모델 | 개선 (기본 X → O) | 유지 (둘 다 O) | 유지 (둘 다 X) | 악화 (기본 O → X) |
| --- | --- | ---: | ---: | ---: | ---: |
| dev | RFT r1 (참고) | 39 | 139 | 37 | 22 |
| dev | ★ RFT r3 | 64 | 151 | 10 | 12 |
| dev | 문장 단위 정답 | | | | |
| dev | RAFT | | | | |
| test | RFT | | | | |
| test | 문장 단위 정답 | | | | |
| test | RAFT | | | | |

오답 원인 (두 기준 동시 통과를 못 한 문항):

| 시험지 | 모델 | 검색 근거 부족 (지문에 답 없음) | 근거 누락 (길이 제한으로 잘림) | 근거 해석 오류 (지문에 있는데 틀림) |
| --- | --- | ---: | ---: | ---: |
| dev | 기본 모델 | 0 | 0 | 74 (r1 첫 판정 76) |
| dev | RFT r1 (참고) | 0 | 0 | 59 |
| dev | ★ RFT r3 | 0 | 0 | 22 |
| dev | 문장 단위 정답 | | | |
| dev | RAFT | | | |
| test | 기본 모델 | | | |
| test | RFT | | | |
| test | 문장 단위 정답 | | | |
| test | RAFT | | | |

정답 지문을 넣고 입력을 자르지 않으므로 앞의 두 칸이 0이 아니면 시험지부터 확인한다. 표현만 다른 답은 오답이 아니고, 호출 실패는 실행 실패로 따로 센다.

판정 절차:

| 항목 | 기록 |
| --- | --- |
| 공통 20문항 | 채점 대상 문항에서 고르고 ID를 검수 전에 적는다. 모델명·배정 페르소나를 가리고 답 순서를 섞어 팀원 전원이 따로 채점한 뒤, 불일치를 토의해 합의한다 |
| 나머지 문항 | 분담 내용. 모델 사이에 통과가 갈린 문항은 두 번째 검수자가 대조한다 |
| 말투 | 정확성·입력 근거 판정을 마친 뒤 배정 페르소나를 공개하고 O/X를 단다 |
| 문항별 판정 파일 | 문항 ID, 배정 페르소나, 익명 답변, 정확성·입력 근거(채점 대상만), 말투, 근거 문구, 판정 이유, 재검수 결과 |

## 6. 눈에 띄는 문항

개선 사례와 악화 사례(기본 모델이 더 나은 사례)를 각각 남긴다.

| 시험지 | 문항 ID | 페르소나 | 모델 | 기본 모델 답 | 이 모델 답 | 원문 근거 문장 | 관찰 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev | train:2617 | thread_keeper | RFT r3 | 1966년 과학우주상임위에서 강조하며 법안 제안 후 1973년 OTA 설립 … 확인할 수 있어 (정확성 X · 근거 X) | 물은 건 법안 낸 뒤 어떻게 OTA가 생겼냐잖아. 다다리오가 법안을 내고 논의를 거쳐 1973년에 OTA가 생겼어 | 정답 구절 '논의를 거쳐' | 개선. 질문이 묻는 '어떻게'를 짚고 정답 구절을 넣음 |
| dev | train:48045 | source_regular | RFT r3 | '소비자집단소송'과 '대표단체소송' 두 가지 형태를 제시 (통과) | ‘대표단체소송’이 핵심이야. … 대표단체가 손해배상청구소송을 낼 수 있게 해준다는 거지 | 정답 '소비자집단소송 및 대표단체소송' | 악화. 한 단어를 짚는 페르소나 형식 때문에 두 요소 중 하나만 말함. r3 악화 12개 대부분이 이 유형 |
| dev | 전항록 39문항 | dry_joker | RFT r2 → r3 | — | r2: 39문항 답이 7종(같은 농담 반복) → r3: 37종 | — | 약점 1 해결. 다만 r3에서 3개가 글 주제(선거)를 건드려 말투 X |
| dev | 철민 39문항 | claim_checker | RFT r2 → r3 | — | 정답을 흘린 주장 r2 9 → r3 10 | — | 철민 행 2배는 효과 없음 |

## 7. 재현과 변경 기록

```bash
# 저장소 루트에서. Windows는 python -X utf8로 실행한다
python -X utf8 -m research.experiments.yongseok.261204-rft.calibrate_filter     # 필터 기준 확인: 통과 195, 그중 동시 통과 187
python -X utf8 -m research.experiments.yongseok.261204-rft.build_inputs         # 공용 1,658문항 입력
python -X utf8 -m research.experiments.yongseok.261204-rft.sample_candidates --limit 40 --workers 4   # 시험 실행(.env 필요)
python -X utf8 -m research.experiments.yongseok.261204-rft.build_train          # 통과율·탈락 이유 확인
python -X utf8 -m research.experiments.yongseok.261204-rft.sample_candidates --workers 4              # 전체(이어서 뽑음)
python -X utf8 -m research.experiments.yongseok.261204-rft.build_train          # train.jsonl과 train_sha256
# review-sample.csv 50개 확인 → train.jsonl을 드라이브 sft/member1-rft-r1/에 올리고 train_rft_colab.ipynb 실행(L4)
# dev 답: research/evaluation/evaluation_colab.ipynb 마지막 셀 두 줄(model_name, adapter_dir)
```

실행 후 설계가 바뀌면 원래 계획을 지우지 않고 아래 표에 더한다.

| 날짜 | 바꾼 것 | 이유 | 영향받는 비교 | 재실행 여부 |
| --- | --- | --- | --- | --- |
| 2026-12-06 | r2: 학습 입력을 `qa.yaml`에서 `community.yaml` v5 + 페르소나로 바꾸고, r1 정답을 말투 변환 기준서(`261206-rft-r2/convert-guide.md`)대로 페르소나 댓글로 다시 씀 | r1은 말투 47/315로 기본 모델과 같았다. 팀이 학습에 v5 사용을 허용(2026-12-06) | dev 튜닝 | r2 학습·dev 평가 |
| 2026-12-07 | r3: 정답 요소 누락(정답 bigram 재현율 < 0.2)·지문에 없는 인용 검사 추가해 28행 고침, 전항록 207행 전부 서로 다른 잡담으로 다시 씀, 철민 행 2번 | r2 약점: 전항록 답 7종 반복, 철민 정답 흘림 9/39 | dev 튜닝 | r3 학습·dev 평가 |
| 2026-12-07 | 팀원 tone dev loss 파일이 공식 `dev_loss_tone_v2.jsonl`(`81478b51…`)로 바뀌어 tone loss를 다시 잼(L4) | 팀원 파일 교체 | 참고 loss 표만 | 기본·r2·r3 다시 잼 |

r2·r3 재현 (코드 커밋 `b74d939`, 각 파일 맨 위 설명에 입력·출력이 있다):

```bash
python -X utf8 -m research.experiments.yongseok.261206-rft-r2.build_inputs   # v5 입력
python -X utf8 -m research.experiments.yongseok.261206-rft-r2.make_batches --split train   # 말투 변환 묶음 → 변환 → out/
python -X utf8 -m research.experiments.yongseok.261206-rft-r2.assemble --split train   # r2 train.jsonl
python -X utf8 research/experiments/yongseok/261207-rft-r3/check.py --split train      # r3 다시 쓸 후보
PYTHONPATH=. python -X utf8 research/experiments/yongseok/261207-rft-r3/assemble.py    # r3 train.jsonl (1,865행)
# 드라이브 sft/member1-rft-r3/에 올리고 train_rft_colab.ipynb 실행(L4) → evaluation_colab.ipynb로 dev 답·loss
```
