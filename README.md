# 데드 커뮤니티

국회·입법·선거·정당에 관해 대화하는 익명 게시판입니다. 공통 Qwen3-14B 모델에 도메인 SFT를 적용하고, 새 게시글에는 페르소나 8종 중 1~8명이, 새 최상위 댓글에는 1~2명이 무작위로 답합니다. 대댓글에는 대상 댓글에 참여한 페르소나 중 최대 2명이 이어서 답합니다. 과제에서는 같은 질문과 원문으로 학습 전후 답변을 비교한 뒤, 질문만 입력하면 검색해서 학습한 모델이 출처와 함께 답하는 RAG 서비스를 시연합니다.

서비스 코드는 `src/dead_community/`, 공통 학습·평가와 개인 실험은 `research/`에 둡니다. [디렉터리별 역할](docs/03-working-agreement.md#저장소-구조)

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
- [금융·법률 절차 RAG 실험](docs/04-finance-legal-rag.md)
- [실험 규칙과 현황](research/experiments/README.md)

## 1. 서비스 대상과 판정 기준

국회·입법·선거·정당을 주제로 한 익명 게시판 **데드 커뮤니티**를 설계합니다. 사용자가 게시글·댓글·대댓글을 쓰면 커뮤니티 페르소나가 답글을 달며, 이용자는 작성할 때 정한 비밀번호로 해당 글을 삭제할 수 있습니다. 작성 후 수정은 지원하지 않습니다. [서비스 명세와 남은 작업](docs/05-community.md)

## 2. 데이터와 분할

검색 지문 2,933개를 사용합니다. 문서 단위 분할은 학습 5,517문항, 개발 315문항, 최종 평가 후보 498문항입니다. 실제 최종 평가는 후보 중 100문항으로 진행합니다. 문항마다 한 번 검색한 동일 지문으로 기본 모델과 SFT 모델이 각각 100개씩 총 200개 답변을 생성하며, 최소 20문항에서 두 답변을 원문과 직접 대조합니다. [100문항 선정 규칙과 분포](research/evaluation/final/README.md) [BM25 기준선과 실행 방법](research/evaluation/dev/README.md) [연구 데이터와 사용법](data/datasets/finance-legal-mrc/README.md)

현재 데이터셋은 금융·법률 절차 질의응답용 `shchoice/finance-legal-mrc`의 `span_extraction_how`입니다. [데이터 구성과 분할 기준](data/README.md)

## 3. 학습 (SFT)

첫 SFT는 학습 문서 128개에서 한 문항씩 뽑아 Qwen3-14B에 4비트 QLoRA를 적용하도록 구성했다. [모델 버전·학습 설정·Colab 실행법](research/training/README.md)

첫 학습 표본에서 [근거와 선호 이유를 포함한 답변 쌍 3개](data/preference_pairs/pairs.jsonl)를 작성했다. 첫 학습 실행과 완료 로그 기록이 남았다.

## 4. 학습 모델과 복원 기록

작성 예정: 비공개 Hub 제출 커밋 링크(40자리 SHA), 새 Colab 복원 기록(입력 토큰과 답변 대조), 튜터가 회신한 실제 배포 SHA와 호출용 모델명.

## 5. 비교 결과

개발 315문항 전체의 [지정 원문과 기본 모델 응답 대조용 기록](research/evaluation/dev/base-gold.jsonl)을 저장했다. 답변 정확성과 근거 충족 여부는 검수 전이다.

작성 예정:
- 개발 문항, 지정 원문 비교표 (`research/evaluation/dev/`): 개선·유지·악화 문항 수
- 최종 문항, 검색 지문 비교표 (`research/evaluation/final/`): 전체 문항 수, 모델별 응답 성공과 호출 실패 건수, 직접 검토 20문항 이상의 기준별 집계

## 6. 서비스와 Langfuse 기록

FastAPI·SQLite 게시판에서 익명 글과 댓글을 쓰고 페르소나 답글을 받습니다. AI 답글에는 모델명·처리 시간·실제 입력 지문을 표시하며, 모델이 지목한 지문은 인용 표시로 구분합니다. 팀 Langfuse 키 설정 후 대표 요청의 trace 링크를 기록합니다. [앱 코드](src/dead_community/app.py) · [구현 계획](docs/07-mvp-plan.md)

## 7. 실행 방법

```bash
uv sync --group data-prep
test -f .env || cp .env.example .env
uv run --group data-prep pytest
uv run --group data-prep python scripts/check_splits.py
```

로컬 FastAPI는 튜터가 안내한 주소를 `HF_ENDPOINT_URL`에, 호출용 토큰을 `HF_TOKEN`에 넣습니다. 기본 호출명은 `qwen3-14b-base`입니다. 팀 모델 배포 후 회신에 맞춰 `HF_ENDPOINT_URL`과 `SERVICE_MODEL`을 갱신합니다. 업로드용 토큰은 Colab 보안 비밀 `HF_UPLOAD_TOKEN`에 저장합니다. [실습 가이드](https://app.notion.com/424169811838801dad56f02e8b5fbbb7)

저장소 루트에서 [고정 토크나이저 파일 2개를 준비](research/evaluation/dev/README.md)하고 앱을 실행합니다.

```bash
uv run --group data-prep uvicorn src.dead_community.app:app --host 127.0.0.1 --port 8764 --workers 1 --no-access-log
```

브라우저에서 [로컬 게시판](http://127.0.0.1:8764)을 엽니다. SQLite 기본 경로는 `outputs/community/board.sqlite3`이며 `BOARD_DB`로 바꿀 수 있습니다. 이 로컬 구성은 앱 프로세스와 생성 작업자를 하나씩 사용합니다. 작성 후 답글이 순차적으로 나타납니다. 생성 실패 시 작성한 브라우저에서 실패한 답글을 재시도할 수 있습니다. RAG 호출과 추적에는 글 본문·대화·검색 지문을 사용합니다. 팀 Langfuse 키와 호스트를 설정하면 검색 및 생성 span을 기록합니다.

## 8. 발표자료

작성 예정: `presentation/`에 PPTX와 PDF. 발표용 녹화 영상에는 질문 한 건의 실제 답변, 근거 출처, 같은 요청의 Langfuse 기록을 담습니다.
