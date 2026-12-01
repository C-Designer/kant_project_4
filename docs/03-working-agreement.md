# 작업 규칙

네 명이 겹치지 않고 병렬로 작업하기 위한 규칙입니다.

## 저장소 구조

```
kant_project_4/
├── README.md               제출용 README (평가자가 보는 입구)
├── docs/                   과제 분석, 의사결정, 작업 규칙
├── data/
│   ├── raw/finance-legal-mrc/       원본 Parquet (로컬)
│   ├── processed/finance-legal-mrc/ 검색 지문·문항 매핑 (로컬)
│   ├── splits/             [공용] 학습·개발·최종 분할 목록
│   └── preference_pairs/   [공용] 선호쌍 (3쌍 이상)
├── config/generation.yaml  [공용] 두 모델에 똑같이 쓰는 생성 설정과 입력 길이 예산
├── prompts/qa.yaml         [공용] 두 모델에 똑같이 쓰는 프롬프트 템플릿
├── src/dead_community/              [공용] 검색, 프롬프트 조립, 모델 호출, 평가, FastAPI
├── scripts/                [공용] 분할 중복 검사 등
├── eval/
│   ├── dev/                [공용] 개발 문항 지정 원문 비교표
│   └── final/              [공용] 최종 문항 검색 지문 비교표
├── experiments/
│   ├── _template/          실험 기록 양식
│   └── <이름>/             [개인] 각자의 SFT 실험
├── notebooks/              [공용] 새 Colab 복원 노트북 등
└── presentation/           발표자료 (PPTX, PDF)
```

## 공용과 개인

| 영역 | 경로 | 바꾸는 방법 |
| --- | --- | --- |
| 공용 | `data/splits/`, `data/preference_pairs/`, `config/`, `prompts/`, `src/`, `scripts/`, `eval/`, `notebooks/`, `README.md`, `docs/` | 브랜치를 만들어 PR, 1명 승인 뒤 병합 |
| 개인 | `experiments/<본인>/` | main에 바로 푸시 |
| 누구나 | `experiments/README.md`의 실험 현황표 | main에 바로 푸시 |

GitHub에서 강제하지는 않고 약속으로 지킵니다. `.github/CODEOWNERS`가 PR 검토자를 자동으로 지정합니다.

## 동결 시점

한번 동결하면 고치지 않습니다. 고쳐야 하면 팀에 알리고, 이미 돌린 비교를 다시 돌립니다.

| 대상 | 동결 시점 | 이유 |
| --- | --- | --- |
| `data/splits/final.jsonl` (최종 평가 문항) | 첫 SFT 시작 전 | 과제 규칙: 학습 전에 확정하고 답변을 본 뒤 바꾸지 않는다. |
| `data/splits/train.jsonl`, `dev.jsonl` | 첫 SFT 시작 전 | 실험끼리 비교하려면 학습·개발 문항이 같아야 한다. |
| `prompts/qa.yaml`, `config/generation.yaml` | 최종 평가 시작 전 | 두 모델에 같은 지시문과 생성 설정을 줘야 한다. |

## 병렬 작업 흐름

1. **함께 (11/27~11/30)**: 주제와 질문 범위 결정 → 데이터 정제 → 문서 단위 분할 → `check_splits.py` 통과 → 판정 기준 2개 이상 → 분할 동결.
2. **함께**: 기본 모델로 개발 문항 전체 답변 기록 (`eval/dev/`). 모든 실험의 비교 기준이 된다.
3. **각자 (12/1~12/4)**: `experiments/<이름>/`에서 서로 다른 설정으로 SFT. 시작 전에 실험 현황표에 한 줄을 올린다. 끝나면 개발 문항 전체 답변을 남긴다.
4. **병행**: 서비스(FastAPI + BM25 + Langfuse)를 기본 모델로 먼저 연결한다 (STEP 2). 담당자는 [02-decisions.md](02-decisions.md)에 적는다.
5. **함께 (12/7)**: 개발 문항 비교로 시연 버전 선택 → 선호쌍 3쌍 정리 → Hub 제출과 새 Colab 복원 → 튜터에게 배포 요청.
6. **함께 (12/8~12/10)**: 프롬프트·생성 설정 동결 → 최종 문항 전체 실행 → 20문항 이상 나눠서 직접 대조 → README와 발표자료.

## 실험 규칙

[experiments/README.md](../experiments/README.md)를 따릅니다. 핵심은 세 가지입니다.

- 실험 ID는 `<이름>/<YYMMDD>-<짧은-설명>`이고 Hub 브랜치, Langfuse 태그, 비교표에 같은 값을 씁니다.
- 공용 분할·프롬프트·생성 설정을 실험 폴더에 복사해 고치지 않습니다.
- 개발 문항은 전체를 돌리고, 최종 평가 문항은 시연 버전을 확정하기 전에는 열지 않습니다.

## 비교표 형식

`eval/dev/`, `eval/final/`에 문항당 한 줄로 남깁니다 (JSONL 또는 CSV).

| 묶음 | 열 |
| --- | --- |
| 식별 | `question_id`, `doc_id`, `split` (dev / final) |
| 입력 | `question`, `context_type` (지정 원문 / 검색 지문), `context_ids` (보낸 순서대로), `prompt_version` |
| 출력 | `model_version` (기본 모델 또는 실험 ID), `answer`, `status` (ok / call_failed), `latency_ms` |
| 판정 (직접 검토한 문항) | 기준별 충족 여부, `evidence` (근거 원문 문장), `verdict` (개선 / 유지 / 악화), `failure_cause` (검색 근거 부족 / 입력 구성 중 누락 / 근거 해석 오류) |

## 커밋과 보안

- 커밋 메시지는 한국어로, 무엇을 왜 바꿨는지 한 줄.
- `.env`, 토큰, 실제 개인정보는 올리지 않습니다. 노트북은 출력에 토큰이 없는지 확인하고 올립니다.
- 원본 데이터와 모델 파일은 git에 올리지 않습니다 (`.gitignore`).

## 로컬 환경

```bash
uv sync                                  # Python 3.12 가상환경과 패키지 설치
cp .env.example .env                     # 값은 튜터 안내와 팀 Langfuse에서
uv run pytest                            # 테스트
uv run python scripts/check_splits.py    # 분할 중복 검사
```
