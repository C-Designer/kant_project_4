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

[문서 색인 · 주제별 원본과 수정 위치](docs/README.md)

- [과제 분석](docs/01-assignment-brief.md): 필수 과제, 진행 순서, 제출물, 평가표
- [ADR 작성 안내](docs/adr/README.md) · [기존 결정 이력](docs/02-decisions.md)
- [작업 규칙](docs/03-working-agreement.md): 저장소 구조, 공용·개인 영역, 병렬 작업 흐름
- [금융·법률 절차 RAG 실험](docs/04-finance-legal-rag.md)
- [실험 규칙과 현황](research/experiments/README.md)

## 1. 서비스 대상과 판정 기준

국회·입법·선거·정당을 주제로 한 익명 게시판 **데드 커뮤니티**를 설계합니다. 사용자가 게시글·댓글·대댓글을 쓰면 커뮤니티 페르소나가 답글을 달며, 이용자는 작성할 때 정한 비밀번호로 해당 글을 삭제할 수 있습니다. 작성 후 수정은 지원하지 않습니다. [서비스 명세와 남은 작업](docs/05-community.md)

## 2. 데이터와 분할

검색 지문 2,933개를 사용합니다. 문서 단위 분할은 학습 5,517문항, 개발 315문항, 최종 평가 후보 498문항입니다. 최종 평가 100문항에는 두 모델 모두 **입력 최대 3,840토큰(채팅 템플릿 포함), 출력 최대 256토큰**을 사용합니다. 문항마다 한 번 검색한 동일 지문으로 기본 모델과 SFT 모델이 각각 100개씩 총 200개 답변을 생성하며, 최소 20문항에서 두 답변을 원문과 직접 대조합니다. [100문항 선정 규칙과 분포](research/evaluation/final/README.md) [BM25 기준선과 실행 방법](research/evaluation/dev/README.md) [연구 데이터와 사용법](data/datasets/finance-legal-mrc/README.md)

현재 데이터셋은 금융·법률 절차 질의응답용 `shchoice/finance-legal-mrc`의 `span_extraction_how`입니다. [데이터 구성과 분할 기준](data/README.md)

## 3. 학습 (SFT)

첫 SFT는 학습 문서 128개에서 한 문항씩 뽑아 Qwen3-14B에 4비트 QLoRA를 적용하도록 구성했다. [모델 버전·학습 설정·Colab 실행법](research/training/README.md)

첫 학습 표본에서 [근거와 선호 이유를 포함한 답변 쌍 3개](data/preference_pairs/pairs.jsonl)를 작성했다. 후속 SFT로 RFT·문장 단위 정답·RAFT를 비교했고, RAFT 모델(`wonho/261207-raft-tv2`)에 DPO를 추가 학습한 모델로 배포를 교체했다(2026-12-10, 이용석). 첫 SFT인 `team02-sft`는 교체 전 배포 모델이다. [실험 현황](research/experiments/README.md) · [최종 평가 입력 예산](research/evaluation/final/README.md#공통-입력-예산)

## 4. 학습 모델과 복원 기록

2026-12-10에 이용석이 배포 모델을 DPO 모델로 교체했다. [DPO 연구 스펙](research/experiments/yongseok/261209-dpo-tv2/research-spec.md)

| 항목 | 기록 |
| --- | --- |
| 실험 ID | `yongseok/261209-dpo-tv2` |
| 기본 모델 / 리비전 | `unsloth/Qwen3-14B-unsloth-bnb-4bit` / `46105e245750aad3be7fd1d81c21cb03a0e438ed` |
| 시작 모델 | [`wonho/261207-raft-tv2`](research/experiments/wonho/261207-raft-tv2/research-spec-v2.md) (RAFT SFT) |
| 학습 | DPO, 선호쌍 138개, 1 epoch(35 step), 학습률 1e-5, beta 0.1, `r=16` LoRA 어댑터 1개 |
| 런 | `run-r3` (연구 스펙의 추천 런. 배포본과 같은지 확인 필요) |
| `run-r3` 어댑터 sha256 | `95ca73b17b631330d5cdd2394216e45d52568a5fd6099adbe8620a932031a0be` |
| 복원 기록 | 연구 스펙에 입력 2,174토큰, 답변 일치로 기록. Hub 제출본을 새 Colab에서 불러온 결과인지 확인 필요 |
| 비공개 Hub 제출 커밋 (40자리 SHA) | 확인 필요 |
| 튜터가 회신한 배포 SHA | 확인 필요 |
| 호출용 모델명 (`SERVICE_MODEL`) | 확인 필요 |

## 5. 비교 결과

개발 315문항에 지정 원문을 제공했을 때 정확성과 입력 근거를 모두 충족한 답변은 기본 모델 270건(팀 확정), 첫 SFT 278건(Codex 1차 판정)이었다. [모델별 성능과 문항별 판정](research/evaluation/dev/team02-sft.md) · [다음 실험 기록 양식](research/experiments/_template/README.md) · [기본 모델 315문항 실제 검수 과정](research/evaluation/dev/README.md#기본-모델-315문항-실제-검수-과정)

배포한 DPO 모델은 test 채점 대상 75문항에서 규칙 기반 대리 지표 통과가 RAFT SFT 62건, DPO(`run-r3`) 64건이었다. 사람 판정 전 값이며, 위 270·278건과는 문항과 채점 방식이 달라 직접 비교하지 않는다. [DPO 실행 결과](research/experiments/yongseok/261209-dpo-tv2/research-spec.md#3-실행-결과-기록)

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

로컬 생성 작업자는 연결 오류나 HTTP 429·502·503·504가 발생하면 2초, 4초, 8초, 16초 간격으로 최대 5회 시도합니다. 재시도 중인 답글은 대기 상태로 표시되고 뒤에 쌓인 답글도 해당 작업이 끝날 때까지 기다립니다. 시도가 실패할 때마다 대상 ID, 페르소나 ID, 시도 번호, 예외 클래스 이름, 해당하는 경우 HTTP 상태 코드를 경고 로그 한 줄에 기록합니다. 로컬과 Vercel에서 기록하는 답글 생성 시간에는 해당 시도의 모델 초기화 시간이 포함됩니다.

### 학습 검색기로 실행

`.env`에 `RAG_RETRIEVER=learned`를 넣으면 BM25 대신 [학습한 임베딩·리랭커 검색](research/experiments/jeongro/261208-learned-rag/README.md)(dev Hit@5 310/315)으로 지문을 찾습니다. `bm25`로 되돌리면 원래 검색입니다. 학습 모델 두 개(약 4.8GB)는 첫 답글을 만들 때 구글 드라이브에서 한 번 받아 `outputs/rag/jeongro-261208-learned-rag/`에 풀고, 가중치 sha256을 test100 동결 값과 대조합니다. torch 등 검색 모델 패키지는 팀 환경과 판이 달라 실행할 때만 덧붙이므로 `uv.lock`은 바뀌지 않습니다. `-X utf8`은 Windows에서 설정 파일을 UTF-8로 읽게 합니다.

```bash
uv run --group data-prep --with-requirements src/dead_community/rag/learned-requirements.txt python -X utf8 -m uvicorn src.dead_community.app:app --host 127.0.0.1 --port 8764 --workers 1 --no-access-log
```

첫 실행은 torch(Windows 약 3.5GB)와 모델을 받느라 오래 걸립니다. GPU가 없으면 답글마다 리랭커가 수십 초 걸릴 수 있습니다(추정). 모델을 켜지 못하면 오류 로그에 `학습 검색기를 켜지 못했다`와 예외 클래스 이름이 남고 답글 작업은 실패로 처리됩니다.

학습 모델은 [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)·[Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)(Apache-2.0)를 [finance-legal-mrc 파생 데이터](data/datasets/finance-legal-mrc/README.md)(CC BY-SA 4.0)의 train 분할로 학습했습니다.

### 커뮤니티 탐색

[서비스 기능 명세 목록](docs/features/README.md)

- 헤더 하단의 전체/인기 탭과 다중 해시태그 필터로 탐색합니다. 여러 태그를 선택하면 하나라도 포함한 글을 표시하며 검색·정렬·페이지 이동에도 선택을 유지합니다. AI 답글 안내·이용 안내는 푸터에 있으며 모바일 하단에는 홈·검색·글쓰기를 제공합니다.
- 제목·본문 검색, 주제 필터, 최신순·댓글순·공감+댓글순 정렬을 지원합니다. 인기 글은 공감 2개 또는 이용자 댓글 2개 이상인 글만 표시하며, AI 댓글은 인기 점수에서 제외합니다. 최근 작성순·활동순을 구분하고 서버에서 20개씩 검색·페이지 처리합니다.
- 목록은 제목·댓글 수·작성자·작성일·공감을 중심으로 표시합니다. 전체/인기 탭, 번호 페이지와 헤더 검색을 제공하며 상세·글쓰기·취소·삭제 후 목록의 검색어·주제·정렬·페이지를 유지합니다.
- 주제는 여러 해시태그를 선택하며 닉네임은 주사위 버튼으로 새로 생성할 수 있습니다. 닉네임과 삭제 비밀번호는 필수입니다.
- 공감은 브라우저별로 저장됩니다. 임시저장은 글쓰기 화면에서만 제공하며 비밀번호는 저장하지 않습니다.
- 글쓰기 초안은 이 기기의 localStorage에 저장하며 비밀번호는 저장하지 않습니다. 공유 기기에서는 초안 비우기를 사용하세요. 다른 제목·주제로 작성하던 초안과 겹치면 이어쓰기/새로쓰기를 선택하며, 저장 성공 후 이탈 경고는 표시하지 않습니다. 닉네임은 이 브라우저에 기억하고 비밀번호는 기억하지 않습니다.
- AI 답글 안내와 이용 안내 페이지를 제공합니다. AI 답글 안내에는 페르소나 8명의 닉네임과 설명을 표시합니다. 답글의 말투는 각 페르소나의 지침과 예시를 따릅니다. 모델 연결 설정이 없으면 글쓰기 화면에서 안내합니다. 연결 설정 유무는 실제 모델의 정상 응답을 보장하지 않습니다.
- 기존 SQLite DB는 앱 시작 시 주제 컬럼과 반응·알림 읽음 테이블을 자동 추가합니다. 기존 글은 자유 이야기로 분류합니다.

## 8. 발표자료

작성 예정: `presentation/`에 PPTX와 PDF. 발표용 녹화 영상에는 질문 한 건의 실제 답변, 근거 출처, 같은 요청의 Langfuse 기록을 담습니다.

### Vercel 배포

**[운영 게시판 열기](https://kant-dead-community.vercel.app)**

2026년 12월 3일 기준, 운영과 Preview는 각각 별도의 Neon PostgreSQL을 사용한다. 운영 게시판에서 도시재생법 질문을 등록하고, 배포 모델 `team02-sft`가 검색 지문 5개를 받아 출처 `[S1]`을 인용한 댓글을 저장한 것을 확인했다. 이 점검은 게시판·큐·모델 연결을 확인한 것으로, 답변 품질은 [별도 개발 평가](research/evaluation/dev/team02-sft.md)에 기록했다.

2026-12-10에 [DPO 모델로 교체](#4-학습-모델과-복원-기록)했다. 위 점검은 교체 전 기록이며, 교체 후 게시판 점검 결과는 아직 기록하지 않았다.

FastAPI와 AI 답글 워커는 같은 프로젝트에서 배포한다. Vercel 환경에서는 PostgreSQL에 게시판을 보관하고, Vercel Queues의 `community-replies` 구독자가 페르소나별 답변을 생성한다. 게시글과 작업을 한 트랜잭션에서 생성한다. 같은 메시지가 재전달돼도 답글은 한 번만 저장한다.

1. Vercel 프로젝트를 저장소 루트에 연결하고 Preview와 Production에 각각 PostgreSQL의 `DATABASE_URL`을 설정한다. 런타임 DB 계정은 처음 실행할 때 테이블과 인덱스를 생성할 수 있어야 한다.
2. 서버 환경변수에 튜터가 제공한 `HF_ENDPOINT_URL`, 호출용 `HF_TOKEN`, 튜터가 회신한 호출용 모델명을 `SERVICE_MODEL`에 넣는다. 빌드에서 고정 리비전의 토크나이저를 받아 체크섬을 검증한다.
3. Preview에서 글을 작성하고 댓글 생성·출처 표시·새로고침 후 보존을 확인한 뒤 Production에 배포한다. 모델 호출이 실패한 작업은 작성자가 게시판에서 재시도할 수 있다.
