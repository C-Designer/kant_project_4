# KANT 4차 프로젝트: 파인튜닝

`Qwen3-14B`를 분야 문서로 SFT 파인튜닝하고, 같은 질문과 원문으로 학습 전후 답변을 비교한 뒤, 질문만 입력하면 검색해서 학습한 모델이 출처와 함께 답하는 RAG 서비스를 시연합니다.

> 진행 상태: 저장소 준비 단계 (2026-11-27). 주제 확정 전이라 아래 "작성 예정" 항목은 프로젝트를 진행하며 채웁니다.

**LMS 제출 마감은 12월 11일(금) 오전 2시(KST)**입니다. GitHub URL, PPT(X), PDF를 제출합니다. 발표회는 같은 날 11:00~16:00이며 팀별 발표 20분(녹화 시연 포함), 질의응답 10분입니다. [발표회 안내](https://app.notion.com/4252dc3ef514807fa940c3418852e007)

## 팀

| 이름 | GitHub | 기여 |
| --- | --- | --- |
| 김창동 | @C-Designer | 작성 예정 |
| 이용석 | @ysl727727 | 작성 예정 |
| 유원호 | @ho-yu | 작성 예정 |
| 이정로 | @jeongrolee-tech | 작성 예정 |

## 문서

- [과제 분석](docs/01-assignment-brief.md): 필수 과제, 진행 순서, 제출물, 평가표
- [의사결정 기록](docs/02-decisions.md): 확정한 것과 아직 정할 것
- [작업 규칙](docs/03-working-agreement.md): 저장소 구조, 공용·개인 영역, 병렬 작업 흐름
- [실험 규칙과 현황](experiments/README.md)

## 1. 서비스 대상과 판정 기준

작성 예정: 주제, 대상 사용자, 대표 개발 문항과 원문, 답변 판정 기준 2개 이상.

## 2. 데이터와 분할

KoRAG 행정 데이터 정제 결과는 검색용 PDF 106개(2,964쪽), 학습 후보 543문항, 평가 후보 50문항입니다. 개발·최종 분할은 아직 확정 전입니다. [정제 기준, 재실행 방법과 검증 결과](data/korag-admin.md)

같은 PDF에서 기본 추출, 레이아웃, 표 구조, 선택적 OCR, 유형별 혼합의 다섯 정제본도 만들었습니다. [방식별 문항 수와 결과 파일](data/korag-admin-variants.md)

재배포 조건을 확인한 82개 문서·335쪽의 A~E 정제본을 받을 수 있습니다. [데이터 릴리스 v1.0.0](https://github.com/C-Designer/kant_project_4/releases/tag/korag-admin-v1.0.0) · [문서별 이용조건과 공개 범위](data/README.md#공개-배포본-v100)

## 3. 학습 (SFT)

작성 예정: 기본 모델 ID와 버전, 학습 문항 수, 학습 설정, 노트북과 로그 위치, 선호쌍 3쌍 이상 (`data/preference_pairs/`).

## 4. 학습 모델과 복원 기록

작성 예정: 비공개 Hub 제출 커밋 링크(40자리 SHA), 새 Colab 복원 기록(입력 토큰과 답변 대조), 튜터가 회신한 실제 배포 SHA와 호출용 모델명.

## 5. 비교 결과

작성 예정:
- 개발 문항, 지정 원문 비교표 (`eval/dev/`): 개선·유지·악화 문항 수
- 최종 문항, 검색 지문 비교표 (`eval/final/`): 전체 문항 수, 모델별 응답 성공과 호출 실패 건수, 직접 검토 20문항 이상의 기준별 집계

## 6. 서비스와 Langfuse 기록

작성 예정: 서비스 코드 위치, 대표 질문 한 건의 Langfuse trace 링크 또는 캡처 (검색 지문, 최종 모델 입력, 모델 버전, 응답).

## 7. 실행 방법

```bash
uv sync
cp .env.example .env    # Endpoint, Hugging Face, Langfuse 값을 채운다
uv run pytest
uv run python scripts/check_splits.py
```

로컬 FastAPI는 튜터가 안내한 주소를 `HF_ENDPOINT_URL`에, 호출용 토큰을 `HF_TOKEN`에 넣습니다. 기본 호출명은 `qwen3-14b-base`입니다. 팀 모델 배포 후 회신에 맞춰 `HF_ENDPOINT_URL`과 `SERVICE_MODEL`을 갱신합니다. 업로드용 토큰은 Colab 보안 비밀 `HF_UPLOAD_TOKEN`에 저장합니다. [실습 가이드](https://app.notion.com/424169811838801dad56f02e8b5fbbb7)

서비스 실행 명령은 FastAPI 연결 뒤 추가합니다.

## 8. 발표자료

작성 예정: `presentation/`에 PPTX와 PDF. 발표용 녹화 영상에는 질문 한 건의 실제 답변, 근거 출처, 같은 요청의 Langfuse 기록을 담습니다.
