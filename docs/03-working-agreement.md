# 작업 규칙

네 명이 겹치지 않고 병렬로 작업하기 위한 규칙입니다.

## 저장소 구조

```
src/dead_community/
  app.py                   create_app: 설정·저장소·작업자 스레드·미들웨어·라우트를 조립
  settings.py              환경 변수 설정
  api/                     입력 모델(schemas), 브라우저 식별·속도 제한(middleware), 에러 처리(errors), 라우트(routes/)
  board/                   게시글·댓글·대댓글과 비밀번호 삭제, DB 스키마(schema/*.sql)
  personas/                페르소나 선택과 prompts/ 지시문 조회
  corpus/                  말뭉치 읽기·조각 나누기·토크나이저
  rag/                     검색·리랭킹·근거 구성
  prompting/               모델 입력 조립(ContextPacker)
  llm/                     모델 호출 클라이언트
  replies/                 부모 발언에 대한 AI 답글 생성과 작업자
research/
  training/                공통 학습 코드와 Colab 복원 노트북
  evaluation/{dev,final}/  개발·최종 평가 결과
  experiments/             개인 실험 기록과 공통 기록 양식
data/
  datasets/finance-legal-mrc/   Git으로 공유하는 검색 지문과 문항
  splits/, preference_pairs/   공통 분할 목록과 선호쌍
config/, prompts/          연구와 서비스가 공유하는 설정·지시문
scripts/, tests/           분할 검사 도구 및 테스트
docs/, presentation/       설계 문서와 발표 자료
```

## 공용과 개인

| 영역 | 경로 | 바꾸는 방법 |
| --- | --- | --- |
| 공용 | `data/splits/`, `data/preference_pairs/`, `config/`, `prompts/`, `src/`, `scripts/`, `research/evaluation/`, `research/training/`, `README.md`, `docs/` | 브랜치를 만들어 PR로 병합. 팀원 리뷰는 선택 사항 |
| 개인 | `research/experiments/<본인>/` | 브랜치에서 PR로 병합 |
| 누구나 | `research/experiments/README.md`의 실험 현황표 | 브랜치에서 PR로 병합 |

[12월 3일 팀 공지](https://2026kant.slack.com/archives/C0CLHMV4WFL/p1796229312510109)에 따라 개인 실험도 PR로 병합합니다.

`.github/CODEOWNERS`가 담당자에게 리뷰를 요청합니다. PR 작성자는 승인 대기 없이 병합할 수 있습니다.

## 동결 시점

한번 동결하면 고치지 않습니다. 고쳐야 하면 팀에 알리고, 이미 돌린 비교를 다시 돌립니다.

| 대상 | 동결 시점 | 이유 |
| --- | --- | --- |
| `data/splits/final.jsonl` (최종 평가 문항) | 첫 SFT 시작 전 | 과제 규칙: 학습 전에 확정하고 답변을 본 뒤 바꾸지 않는다. |
| `data/splits/train.jsonl`, `dev.jsonl` | 첫 SFT 시작 전 | 실험끼리 비교하려면 학습·개발 문항이 같아야 한다. |
| `prompts/qa.yaml`, `config/generation.yaml` | 최종 평가 시작 전 | 두 모델에 같은 지시문과 생성 설정을 줘야 한다. |

## 병렬 작업 흐름

1. **함께 (11/27~11/30)**: 주제와 질문 범위 결정 → 데이터 정제 → 문서 단위 분할 → `check_splits.py` 통과 → 판정 기준 2개 이상 → 분할 동결.
2. **함께**: 기본 모델로 개발 문항 전체 답변 기록 (`research/evaluation/dev/`). 모든 실험의 비교 기준이 된다.
3. **각자 (12/1~12/4)**: `research/experiments/<이름>/`에서 서로 다른 설정으로 SFT. 시작 전에 실험 현황표에 한 줄을 올린다. 끝나면 개발 문항 전체 답변을 남긴다.
4. **병행**: 서비스(FastAPI + BM25 + Langfuse)를 기본 모델로 먼저 연결한다 (STEP 2). 담당자는 이 작업 규칙에 기록한다.
5. **함께 (12/7)**: 개발 문항 비교로 시연 버전 선택 → 선호쌍 3쌍 정리 → Hub 제출과 새 Colab 복원 → 튜터에게 배포 요청.
6. **함께 (12/8~12/10)**: 프롬프트·생성 설정 동결 → 최종 문항 전체 실행 → 20문항 이상 나눠서 직접 대조 → README와 발표자료.

## 실험 규칙

[research/experiments/README.md](../research/experiments/README.md)를 따릅니다. 핵심은 세 가지입니다.

- 실험 ID는 `<이름>/<YYMMDD>-<짧은-설명>`이고 Hub 브랜치, Langfuse 태그, 비교표에 같은 값을 씁니다.
- 공용 분할·프롬프트·생성 설정을 실험 폴더에 복사해 고치지 않습니다.
- 개발 문항은 전체를 돌리고, 최종 평가 문항은 시연 버전을 확정하기 전에는 열지 않습니다.

## 비교표 형식

`research/evaluation/dev/`, `research/evaluation/final/`에 문항당 한 줄로 남깁니다 (JSONL 또는 CSV).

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

## 줄 끝 (LF)

- 설정·프롬프트·데이터·실험 코드 파일은 sha256 으로 고정해 검사합니다. 줄 끝이 CRLF 로 바뀌면 내용이 같아도 검사가 깨집니다.
- 저장소 루트의 `.gitattributes` 가 모든 텍스트 파일을 LF 로 받게 합니다. `.bat` 파일은 커밋된 그대로(CRLF) 두고 변환하지 않습니다.
- Windows 에서 이 규칙이 들어오기 전에 받은 작업 폴더는 한 번만 다시 받습니다. `git reset --hard` 는 커밋하지 않은 변경을 지우므로, 먼저 커밋하거나 `git stash` 로 치워 둡니다.

```bash
git status                     # 변경이 없어야 합니다
git rm -r --cached . -q        # 인덱스만 비웁니다 (파일은 그대로)
git reset --hard               # .gitattributes 기준으로 다시 받기
git ls-files --eol             # w/ 칸: 텍스트는 w/lf, 빈 파일(.gitkeep)은 w/none, .bat 은 w/crlf
```
