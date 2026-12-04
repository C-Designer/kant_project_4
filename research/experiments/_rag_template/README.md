# 개인 RAG 실험 시작하기

이 폴더를 개인 실험 폴더로 복사한다. 예제 검색기는 표준 라이브러리만으로 제목·본문과 질문의 공통 단어 수를 세는 최소 구현이다. 성능 비교 기준은 팀 BM25다. 아래 명령은 모두 저장소 루트에서 실행한다.

```sh
EXP=research/experiments/wonho/261204-rag-example  # 본인 폴더와 실험 ID로 변경
RUN=outputs/rag/wonho-261204-example-v1          # 실행마다 새 경로
mkdir -p "$(dirname "$EXP")" "$RUN"
cp -R research/experiments/_rag_template "$EXP"    # 최초 한 번만
uv sync --group data-prep
uv run --group data-prep python -m research.evaluation.rag_dev export --out "$RUN/queries.jsonl"

# 이 한 단계만 개인 Python, Docker 또는 다른 언어의 프로그램으로 교체한다.
python3 "$EXP/retrieve.py" --corpus data/datasets/finance-legal-mrc/corpus.jsonl \
  --queries "$RUN/queries.jsonl" --out "$RUN/hits.jsonl"

# 고정 토크나이저를 먼저 준비한다 (research/evaluation/dev/README.md의 재현 및 생성 절).
uv run --group data-prep python -m research.evaluation.rag_dev score \
  --results "$RUN/hits.jsonl" --out "$RUN/score"
```

개인 의존성 파일·잠금 파일, 인덱스 생성·서비스 시작 명령은 복사한 폴더에서 관리한다. Docker를 쓰면 포트와 볼륨 이름도 실험별로 나눈다. 생성 DB, 인덱스, 모델 캐시, 전체 입출력은 무시되는 `outputs/`에 둔다. 실행 명령·설정·비식별 예시·작은 집계표는 개인 폴더에 커밋한다.

## 실행 전 기록

- 담당자 / 실험 ID / 기반 Git SHA
- 가설과 비교 대상 / 한 번에 변경할 요소
- 원본 자료 범위와 버전 / 파싱·표 변환·청크 분할 규칙
- 임베딩·검색기·리랭커·모델 리비전 / 시드 / 설정
- 실행 환경·장비 / 설치·색인·실행·재현 명령

## 실행 후 기록

| 실험 | 문항 수 | 성공 / 실패 | Hit@5 | 입력 Hit | 검색 지연 중앙값 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 공용 BM25 | 315 | 기존 보고서 참조 | 282/315 | 282/315 | 동일 장비 재측정 시 기입 |
| 이번 실행 | | | | | |

개선·악화 문항 ID와 근거, 실행 비용이나 제약, 다음 결정을 기록한다. 채점 결과는 원본 지문 ID 수준이므로 표의 수치나 셀을 제대로 가져왔는지는 실제 입력으로 확인한다.
