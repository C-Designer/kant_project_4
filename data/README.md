# data

| 경로 | git | 내용 |
| --- | --- | --- |
| `data/raw/` | 제외 | Hugging Face에서 내려받은 원본. 각자 내려받는다. |
| `data/processed/` | 제외 | 정제한 문서·문항. 스크립트로 다시 만들 수 있어야 한다. |
| `data/splits/` | 포함 (공용) | 학습·개발·최종 평가 분할 목록. 팀 전체가 같은 파일을 쓴다. |
| `data/preference_pairs/` | 포함 (공용) | 학습 문항으로 만든 선호쌍 (팀당 3쌍 이상). |

KoRAG 행정 원본과 정제 결과는 [정제 기준·실행 방법·검증 결과](korag-admin.md)에서 재현할 수 있습니다. 검색에는 `data/processed/korag_admin/pages.jsonl`을 사용하고 QA 후보는 별도 파일에서 읽습니다.

같은 원본을 기본 추출(A), 레이아웃(B), 표 구조(C), 선택적 OCR(D), 유형별 혼합(E)으로 처리한 자료는 `data/processed/korag_admin_variants/`에 있습니다. [방식별 결과와 공통 문항 비교](korag-admin-variants.md)

## 분할 목록 형식

`data/splits/train.jsonl`, `dev.jsonl`, `final.jsonl` — 한 줄에 문항 하나.

```json
{"question_id": "q-0001", "doc_id": "출입국관리법_시행규칙.pdf", "context_sha256": "…"}
```

- `doc_id`: 원본 문서 ID 또는 출처 파일명. 같은 문서에서 나온 문항은 모두 같은 분할에 둔다.
- `context_sha256`: 지문 본문의 해시. 문서 ID가 달라도 본문이 같은 경우를 찾는 데 쓴다.
- 정답(`answer`)은 분할 목록에 넣지 않는다. 채점용 정답은 검색 대상과 따로 관리한다.

분할을 만들거나 고친 뒤에는 중복 검사를 돌린다.

```bash
uv run python scripts/check_splits.py
```

## 주제별 분할 확인

- **FinDart**를 선택하면 가이드 JSON의 평가 후보 ID 129개를 원본 숫자형 `doc_id`와 대조합니다. 원본 전체 기준 평가 후보 1,299문항, 학습·개발 후보 13,145문항인지 확인한 뒤 서비스 범위에 맞게 최종 목록을 확정합니다. 실제 선택한 분할 사이에 같은 지문이 있으면 건수와 평가 포함 여부를 기록합니다.
- **KoRAG 행정**을 선택하면 PDF 파일명 양끝의 공백과 줄바꿈을 제거한 뒤 같은 PDF를 하나로 묶습니다. 학습 문서와 겹치는 평가 후보 문항을 제외하고 남은 문항 수를 기록합니다. 이 정리는 분할 목록 생성 전에 수행합니다.

평가 후보 ID 목록과 주제별 원본 준비 절차는 [데이터 준비 가이드](https://app.notion.com/42316981183880f79e70c50c319c3e90)를 따릅니다.

## 선호쌍 형식

`data/preference_pairs/pairs.jsonl` — 한 줄에 한 쌍. 학습 문서에서만 만든다.

```json
{"question_id": "q-0100", "question": "…", "context": "…", "chosen": "…", "rejected": "…", "evidence": "원문 근거 문장", "reason": "선호 이유", "author": "changdong"}
```
