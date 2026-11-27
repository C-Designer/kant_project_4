# data

| 경로 | git | 내용 |
| --- | --- | --- |
| `data/raw/` | 제외 | Hugging Face에서 내려받은 원본. 각자 내려받는다. |
| `data/processed/` | 제외 | 정제한 문서·문항. 스크립트로 다시 만들 수 있어야 한다. |
| `data/splits/` | 포함 (공용) | 학습·개발·최종 평가 분할 목록. 팀 전체가 같은 파일을 쓴다. |
| `data/preference_pairs/` | 포함 (공용) | 학습 문항으로 만든 선호쌍 (팀당 3쌍 이상). |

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

## 선호쌍 형식

`data/preference_pairs/pairs.jsonl` — 한 줄에 한 쌍. 학습 문서에서만 만든다.

```json
{"question_id": "q-0100", "question": "…", "context": "…", "chosen": "…", "rejected": "…", "evidence": "원문 근거 문장", "reason": "선호 이유", "author": "changdong"}
```
