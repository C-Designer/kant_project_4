# data

| 경로 | git | 내용 |
| --- | --- | --- |
| `data/raw/` | 제외 | Hugging Face에서 내려받은 원본. 각자 내려받는다. |
| `data/processed/` | 제외 | 정제한 문서·문항. 스크립트로 다시 만들 수 있어야 한다. |
| `data/splits/` | 포함 (공용) | 학습·개발·최종 평가 분할 목록. 팀 전체가 같은 파일을 쓴다. |
| `data/preference_pairs/` | 포함 (공용) | 학습 문항으로 만든 선호쌍 (팀당 3쌍 이상). |

KoRAG 행정 원본과 정제 결과는 [정제 기준·실행 방법·검증 결과](korag-admin.md)에서 재현할 수 있습니다. 검색에는 `data/processed/korag_admin/pages.jsonl`을 사용하고 QA 후보는 별도 파일에서 읽습니다.

같은 원본을 기본 추출(A), 레이아웃(B), 표 구조(C), 선택적 OCR(D), 유형별 혼합(E)으로 처리한 자료는 `data/processed/korag_admin_variants/`에 있습니다. [방식별 결과와 공통 문항 비교](korag-admin-variants.md)

### 공개 배포본 v1.0.0

[GitHub 릴리스](https://github.com/C-Designer/kant_project_4/releases/tag/korag-admin-v1.0.0)에서 A~E ZIP과 SHA256SUMS를 받을 수 있습니다. 다섯 ZIP은 같은 82개 문서의 335쪽을 담습니다. 전체 106개 문서의 원본 PDF 해시, 발행기관, 게시처, 공공누리 판정, 페이지 제외 근거는 [문서별 검토 기록](korag-admin-rights.jsonl)에 있습니다.

- 2026년 11월 30일 원본 PDF 표시와 공식 출처를 대조해 84개 문서에서 변경·재배포 조건을 확인했습니다. 변경금지 4개, 허락 미확인 18개는 보류했습니다. 확인된 문서 중 2개는 기명 명부·연락처 등 페이지 검토를 거친 뒤 배포할 쪽이 남지 않았습니다.
- 공개 문서는 제1유형 79개와 제2유형 3개입니다. 모두 출처를 표시해야 하며 제2유형은 비상업적 이용 조건이 추가됩니다. ZIP 안의 `ATTRIBUTION.md`에서 개별 출처와 이용조건을 확인할 수 있습니다. [공공누리 제1유형](https://www.kogl.or.kr/info/licenseType1.do) · [공공누리 제2유형](https://www.kogl.or.kr/info/licenseType2.do)
- ZIP에는 공개 페이지의 본문·표, 적용 방식, 근거 페이지가 전부 공개된 문항의 위치 인덱스가 있습니다. KoRAG 질문·증강 질문·참고답변은 별도 재배포 허락을 확인하지 못해 원문 문자열을 제외했습니다. 인덱스의 샤드, 행 번호, 원본 ID를 사용하면 같은 리비전의 원본 문항에 연결할 수 있습니다. [KoRAG 데이터 카드](https://huggingface.co/datasets/LDCC/korag/blob/f69d65face57630d3f784f35d37e8174bcd8fc97/README.md)
- 공개 범위에서 D의 OCR 채택은 0쪽으로, D의 본문은 A와 같습니다. E는 본문 정렬 216쪽, 본문·표 혼합 99쪽, 기본 추출 복귀 20쪽입니다. 전체 정제본의 수치는 위 비교 문서에서 별도로 확인할 수 있습니다.

전체 정제본을 생성한 뒤 저장소 루트에서 `python -m scripts.package_korag_release`를 실행하면 동일한 ZIP과 SHA256SUMS가 `data/processed/korag_admin_release/`에 생성됩니다. 다운로드 무결성은 파일 6개를 같은 디렉터리에 둔 뒤 `shasum -a 256 -c SHA256SUMS`로 확인합니다.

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
