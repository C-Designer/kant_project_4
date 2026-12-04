# data

| 경로 | git | 내용 |
| --- | --- | --- |
| `data/raw/` | 제외 | Hugging Face에서 내려받은 원본. 각자 내려받는다. |
| `data/processed/` | 제외 | 정제한 문서·문항. 스크립트로 다시 만들 수 있어야 한다. |
| `data/splits/` | 포함 (공용) | 학습·개발·최종 평가 분할 목록. 팀 전체가 같은 파일을 쓴다. |
| `data/preference_pairs/` | 포함 (공용) | 학습 문항으로 만든 선호쌍 (팀당 3쌍 이상). |

## 금융·법률 절차 데이터

클론하면 검색 지문 2,933개와 학습·개발 후보 5,832문항, 평가 후보 498문항을 바로 사용할 수 있습니다. [Git에 포함된 주제별 연구 데이터](datasets/finance-legal-mrc/README.md)

과제에서 사용하는 데이터는 한국어 `shchoice/finance-legal-mrc`의 절차·방법형 `span_extraction_how`다. 원본은 train 61,746문항과 test 9,124문항이며 데이터 카드의 라이선스 표기는 CC BY-SA 4.0이다. [데이터 카드](https://huggingface.co/datasets/shchoice/finance-legal-mrc) · [과제 원문](https://app.notion.com/p/teamsparta/4-Fine-tuning-4252dc3ef51480dca55ce271fbc903d8) · [데이터 준비 가이드](https://app.notion.com/42316981183880f79e70c50c319c3e90)

- `question`은 질문, `context`는 근거 지문, `answer_text`는 짧은 발췌 정답, `doc_title`은 문서 제목이다. 가이드 예시는 train의 0 기반 행 번호 33070이다.
- 확인한 리비전은 `862644c8087f7a1971801df84cebb1144a422ac7`이다. validation과 test Parquet의 파일 해시가 같아 평가 풀은 9,124행으로 한 번만 센다. [분할 파일 메타데이터](https://huggingface.co/api/datasets/shchoice/finance-legal-mrc/tree/862644c8087f7a1971801df84cebb1144a422ac7/span_extraction_how)
- train에서 문서 단위로 학습·개발을 나누고 test에서 최종 문항을 학습 전에 확정한다. 제목의 공백·줄바꿈을 정리하고 본문까지 대조해 학습·개발과 겹치는 최종 후보를 제외한다. 한 지문에서 나온 여러 질문은 함께 배정한다.
- 짧은 발췌 답에 주체·선행 절차·조건이 빠졌는지 본문과 대조한다. 원문 판정 기준을 2개 이상 정하고 최종 평가에서 서로 다른 20문항 이상에 대해 기본 모델과 학습 모델의 답을 직접 대조한다.
- 검색에는 지문과 문서 출처를 넣고, 질문과 정답은 평가용으로 관리한다. 검색 Hit는 원본 행에서 연결한 context_id로 측정한다.

## 로컬 원본 배치

저장소 루트에서 Hugging Face CLI로 고정 리비전의 학습·평가 파일을 받는다.

```bash
uvx --from huggingface-hub hf download shchoice/finance-legal-mrc --repo-type dataset --revision 862644c8087f7a1971801df84cebb1144a422ac7 --local-dir data/raw/finance-legal-mrc span_extraction_how/train-00000-of-00001.parquet span_extraction_how/test-00000-of-00001.parquet
```

정제 산출물은 `data/processed/finance-legal-mrc/`에 둔다. 지문별 검색 레코드에는 문서 제목·지문 ID·본문을, 문항별 평가 레코드에는 원본 split·행 번호·질문·기대 답·근거 지문 ID를 기록한다. 동결한 분할은 학습 5,517문항, 개발 315문항, 최종 평가 후보 498문항이다. 후보 목록은 `final_candidates.jsonl`에 보존하고, 실제 평가에는 `final.jsonl`의 100문항을 사용한다. [공용 분할 목록](splits/)

## 분할 목록 형식

`data/splits/train.jsonl`, `dev.jsonl`, `final.jsonl` — 한 줄에 문항 하나.

```json
{"question_id": "q-0001", "doc_id": "금융문서-0001", "context_sha256": "…"}
```

- `doc_id`: 원본 문서 ID 또는 출처 파일명. 같은 문서에서 나온 문항은 모두 같은 분할에 둔다.
- `context_sha256`: 지문 본문의 해시. 문서 ID가 달라도 본문이 같은 경우를 찾는 데 쓴다.
- 정답(`answer`)은 분할 목록에 넣지 않는다. 채점용 정답은 검색 대상과 따로 관리한다.

분할을 만들거나 고친 뒤에는 중복 검사를 돌린다.

```bash
uv run python scripts/check_splits.py
```

## 선호쌍 형식

`data/preference_pairs/pairs.jsonl` — 한 줄에 한 쌍. 학습 문서에서만 만든다.

```json
{"question_id": "q-0100", "question": "…", "context": "…", "chosen": "…", "rejected": "…", "evidence": "원문 근거 문장", "reason": "선호 이유", "author": "changdong"}
```
