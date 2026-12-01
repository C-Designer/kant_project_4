# jeongro/261130-preprocessing-comparison

## 한 줄 요약

팀 기본 정제(`scripts/prepare_korag_admin`, A) 지문을 기준으로 둔다. 정제 시도 네 가지가 기본 모델의 답과 검색 순위를 바꾸는지 개발 문항으로 확인한다. 학습은 하지 않는다.

## 시험하는 것과 고른 이유

2026-11-30에 이미 있는 자료로 먼저 쟀다. 전체 2,964쪽, 후보 598문항, 팀 공개 ZIP 82개 문서다. 결과가 바뀔 여지가 있는 것만 남겼다.

| 시험 | 바꾸는 것 | 무료 점검 결과 | 무엇으로 재나 |
| --- | --- | --- | --- |
| 표 복원 (`tables`) | 검증된 표를 `행 │ 칸` 모양으로 (팀 C) | 공개 175문항 중 74문항의 지문이 바뀐다. 그중 21문항은 답 숫자가 검증된 표 칸에 있다. 지문 최대 토큰은 1,562에서 1,781이 된다. | 기본 모델 답 → 사람 판정 |
| 두 단 정렬 (`two_columns`) | 두 단 쪽만 왼쪽 단부터 (팀 B) | 두 단 쪽은 2,964쪽 중 236쪽이다(팀 보고). 걸리는 문항 수는 추출 전이라 확인 불가다. | 기본 모델 답 → 사람 판정 |
| 띄어쓰기 복원 (`spacing`) | 공백을 잃은 쪽에 kiwi 띄어쓰기 | 공백 없이 20자 넘게 붙은 한글 덩어리가 3개 이상인 쪽이 226쪽(18개 문서)이다. 후보 84문항(14%)의 근거가 여기에 걸린다. kiwi는 226쪽 모두에서 공백 아닌 글자를 바꾸지 않았다. | 기본 모델 답 → 사람 판정 |
| 검색 제목 (`compare_title_search.py`) | BM25 색인의 쪽마다 문서 제목 낱말을 붙인다 | 598문항에서 hit@1이 .629→.651(+13문항), hit@3이 .841→.855다. 상위 3쪽에 12문항이 새로 들고 4문항이 빠졌다. 개인 폴더 추출본으로 잰 값이다. | hit@1·3·5 (모델 없음) |

## 뺀 것과 이유

| 시도 | 뺀 이유 (2026-11-30 측정) |
| --- | --- |
| OCR (팀 D) | OCR로 바뀌는 쪽이 100쪽인데, 학습·평가 후보 문항은 하나도 바뀌지 않는다. macOS 전용이다. |
| 목차 쪽 빼기 | hit@3 +3문항, hit@5 −2문항으로 오르내림이 비슷하다. |
| 공백·쪽 번호·목차 점선 정리 | 토큰이 2.1% 준다. 검색 상위 3쪽 근거가 입력 한도에 다 들어가는 문항은 458에서 464로 6문항만 는다(입력 조립 방식은 추정). |
| NFKC 정규화 | 근거 쪽 382쪽 중 297쪽이 바뀌고, 그중 해로운 변화가 많다. 글머리 `ㅇ`(275번)는 다른 글자가 되고 `①②③`은 `1 2 3`이 된다. |
| 표를 Markdown으로 | 토큰이 `│` 형식과 거의 같다(−0.2%). 표 복원이 효과가 있을 때 다음으로 볼 일이다. |
| 학습 문항 거르기 변경 | 학습을 다시 해야 잴 수 있다. 팀은 튜터 기준을 그대로 쓴다. |

## 실행 전 예측

- **표 복원**: 표 칸의 숫자를 묻는 문항에서 답이 가장 많이 바뀌고, 맞는 쪽으로 바뀔 것이다. 지문이 길어져 입력 한도를 넘는 요청이 몇 개 생길 수 있다.
- **두 단 정렬**: 해당 문항이 적어 차이를 말하기 어려울 것이다. 팀 기본 정제는 좌표로 정렬(`sort=True`)해서 두 단 쪽의 문단이 섞일 수 있다(추정). 그런 쪽에서만 차이가 날 것이다.
- **띄어쓰기 복원**: 답이 바뀌는 문항은 있겠지만 맞고 틀림은 크게 바뀌지 않을 것이다. 모델이 붙은 글도 대체로 읽기 때문이다. kiwi가 고유명사를 잘못 가르는 곳(예: 수해상습지 → 수 해상 습지)에서는 오히려 나빠질 수 있다.
- **검색 제목**: hit@1이 조금 오를 것이다. 개발 문항이 50개 안팎이면 1~2문항 차이라서 우연과 구별하기 어렵다.

## 실행 순서 (저장소 루트, PowerShell)

먼저 공용 질문 세트를 받는다. 결과는 질문 세트마다 `data/processed/korag_admin_trials/<세트 이름>/`에 쌓인다. **최종(final) 문항으로는 돌리지 않는다.** 도구가 멈춘다. 정제 방식을 최종 문항으로 고르면 최종 평가가 오염되기 때문이다(`experiments/README.md` 규칙 2).

```powershell
$env:PYTHONPATH = "."
# 0) 팀 정제: 후보 문항과 검색용 전체 쪽 (한 번만)
uv run --group data-prep python -m scripts.prepare_korag_admin
# 1) 근거 쪽을 A·B·C로 뽑기 (한 번만, 몇 분 걸린다)
uv run --group data-prep python experiments/jeongro/261130-preprocessing-comparison/extract_trial_pages.py
# 2) 시험 요청 만들기: 지문이 바뀌는 문항만 요청이 생긴다
uv run --group data-prep --with kiwipiepy python experiments/jeongro/261130-preprocessing-comparison/prepare_trials.py --questions data/splits/dev.jsonl
# 3) 검색 비교 (모델 없음)
uv run --group data-prep --with kiwipiepy python experiments/jeongro/261130-preprocessing-comparison/compare_title_search.py --questions data/splits/dev.jsonl
# 4) 답 받기: .env의 HF_ENDPOINT_URL(/v1까지)·SERVICE_MODEL·HF_TOKEN. 끊기면 같은 명령을 다시 돌린다
uv run --group dev python experiments/jeongro/261130-preprocessing-comparison/ask_trials.py --questions data/splits/dev.jsonl
# 5) 판정 시트와 요약
uv run --group data-prep python experiments/jeongro/261130-preprocessing-comparison/build_trial_sheet.py --questions data/splits/dev.jsonl
```

로컬 1.7B로 4단계를 먼저 시험하려면 `--endpoint-url http://127.0.0.1:8001/v1 --model qwen3-1.7b-base`를 붙인다. 그 결과로 판정 시트를 만들기 전에 `answers.jsonl`을 지운다. 지우지 않으면 14B 답과 섞인다.

## 결과 파일 (`data/processed/korag_admin_trials/<세트 이름>/`, git 제외)

| 파일 | 내용 |
| --- | --- |
| `requests.jsonl` | 보낸 지시문·사용자 메시지·지문, 입력 토큰(ChatML 기준), 한도 초과 여부. 참고 답은 넣지 않는다. |
| `answers.jsonl` | 요청별 답, 종료 이유, 지연. 실패도 남긴다. |
| `title_search.json` | 문항별 근거 쪽 순위 (제목 없음 / 제목 붙임) |
| `judge_sheet.csv` | 두 답이 다른 문항만. 기준1·2 O/X 칸은 사람이 채운다. |
| `summary.md` | 시험별 문항 수, 답이 달라진 수, 지문 밖 숫자를 쓴 답 수, 실패 수 |

## 결과 (실행 후 채운다)

| 시험 | 지문이 바뀐 문항 | 답이 달라짐 | 정제 쪽이 나음 | 기본 쪽이 나음 | 같음 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 표 복원 | | | | | |
| 두 단 정렬 | | | | | |
| 띄어쓰기 복원 | | | | | |

| 검색 | hit@1 | hit@3 | hit@5 |
| --- | ---: | ---: | ---: |
| 제목 없음 | | | |
| 제목 붙임 | | | |

## 한계

- 기본 모델로 잰 결과다. SFT 뒤에는 달라질 수 있다.
- 개발 문항이 50개 안팎이면 시험마다 바뀌는 문항이 수십 개 이하다. 1~2문항 차이는 우연과 구별되지 않는다.
- 입력 토큰은 ChatML로 셌다. Endpoint의 Qwen3 템플릿은 몇 토큰 더 붙일 수 있다.
- 검색은 개인 실험과 같은 kiwi 품사 규칙과 BM25 기본값(k1 1.5, b 0.75)으로 쟀다. 팀 서비스의 검색 설정이 정해지면 다시 잰다.
- kiwi 띄어쓰기는 고유명사·약어를 잘못 가르기도 한다(공운위 → 공 운 위). 공백 아닌 글자가 바뀌는 복원은 버리지만, 잘못 가른 공백은 막지 못한다.
