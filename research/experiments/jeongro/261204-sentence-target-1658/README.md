# jeongro/261204-sentence-target-1658

## 한 줄 요약
정답을 발췌 조각에서 **그 조각이 든 지문 문장**으로 바꾸고, 말끝만 배정 페르소나 말투로 바꿔 학습한다. 첫 SFT가 틀린 이유가 답이 짧아서가 아니라 **같은 문장 안에서 엉뚱한 쪽을 잘라 내서**였기 때문이다. 설계, 실행 전 예측, 결과는 [연구 스펙](research-spec.md)에 적는다.

## 파일
- `build_sentence_targets.py`: train.jsonl(1,244줄), dev.jsonl(315줄, loss용), summary.json을 만든다. 같은 입력이면 같은 파일이 나온다.
- `train_sentence_target.py`: 학습한다. 학습 값과 정답 토큰 처리는 RFT(`train_rft.py`)와 같고 입력 파일 모양만 다르다.
- `train_colab.ipynb`: Colab L4에서 데이터 만들기, 학습, 생성 종료 점검을 차례로 돌린다.
- `research-spec.md`: 팀 연구 스펙. 1~3절이 설계다.
- 테스트: `tests/test_sentence_targets.py`, `tests/test_sentence_target_training.py`

## 정답 만드는 규칙
- 지문에서 `answer_text`를 찾아 앞뒤 문장 끝까지 넓힌다(`research/training/sample_sentence_targets.py`).
- 앞머리 글머리 기호와 접속어를 뗀다. 200자를 넘거나, 앞 내용을 가리키는 말로 시작하거나, 괄호·따옴표 짝이 안 맞으면 `answer_text`로 대체한다.
- 정답 조각이 지문에 여러 번 나오면 어느 문장이 정답인지 알 수 없어서 `answer_text`로 대체한다. 첫 위치를 고르면 질문과 다른 문장이 들어갔다(train 13줄 확인).
- 말끝: short_anon·source_regular·lurker는 ~임, notice_regular·thread_keeper·curious_newbie는 반말로 바꾼다. community.yaml v5의 말투 예시를 따른 것이다.
- notice_regular·thread_keeper·lurker는 끝에 ㅋㅋ를 붙인다. 사고·피해 낱말이 든 문장에는 붙이지 않는다.
- 끝에 ` [S1]`을 붙인다. 전항록·철민 배정 문항은 캐릭터 행동 답을 만들 수 없어 학습에서 뺀다.
- 말끝을 고른 과정: 14개 선택지를 train 전수로 비교했다. 지시문만으로는 말투가 안 나왔고, 다른 모델로 고쳐 쓰면 "문장 그대로" 가설을 시험할 수 없다. 규칙만 바꾸면 반말 페르소나 정답의 반말 비율이 62%에서 약 93%로 오른다(측정).

## 실행
Colab: `train_colab.ipynb`를 열고 런타임을 L4로 바꾼 뒤 위에서부터 실행한다. 1절 값(코드 커밋, train·dev sha256)은 채워져 있다.

로컬에서 데이터만 다시 만들 때(저장소 루트, Windows):

```bash
git show HEAD:prompts/community.yaml > community-v5.yaml   # 작업 트리는 CRLF라 sha가 다르다
python -X utf8 -m research.experiments.jeongro.261204-sentence-target-1658.build_sentence_targets --out-dir outputs/sentence-target --prompt community-v5.yaml
```

로컬 GPU 점검(transformers·peft가 있는 환경, 작은 모델):

```bash
python -X utf8 -m research.experiments.jeongro.261204-sentence-target-1658.train_sentence_target --train outputs/sentence-target/train.jsonl --run-dir <폴더> --local-model Qwen/Qwen3-0.6B --check-dev outputs/sentence-target/dev.jsonl
```

## 진행 순서
1. [x] 실험 계획과 예측 (스펙 1~3절)
2. [x] 학습 문항 1,658개 목록 (PR #31)
3. [x] 정답 문장 규칙 (train 표본 20개)
4. [x] 정답 문장과 말투 만들기, 테스트
5. [x] 무료 점검: 끝 토큰 `<|im_end|>` 출력층 행이 학습됨, pad와 eos가 다름, 팀 토큰 계산과 transformers 채팅 템플릿이 토큰까지 같음, 14B 토크나이저로 train 1,244줄 모두 정답만 학습 대상이고 끝 토큰 포함, 다른 패키지 조합에서 다시 만들어도 sha256이 같음
6. [x] 학습 코드 (RFT와 같은 학습 값)
7. [ ] 같은 계열 작은 모델(Qwen3-0.6B)로 로컬에서 1 epoch 끝까지: 노트북 GPU(8GB) 메모리가 모자라 156 step 중 95 step에서 멈췄다. 확인한 것: 전체 156 step, loss 0.43 → 0.07, 50 step 체크포인트, 이어 하기 시작. 학습 뒤 생성이 `<|im_end|>`에서 멈추는 것은 2 step 점검에서만 확인했다. Colab L4(24GB)에서 노트북 5절이 다시 확인한다
8. [x] Colab L4 학습 (r1): 156/156 step, 평균 train loss 0.0712, 마지막 기록 0.0261, 학습 직후 dev 3문항 생성이 모두 `<|im_end|>`로 끝남
9. [ ] dev 정답 loss, dev 답 생성·판정
