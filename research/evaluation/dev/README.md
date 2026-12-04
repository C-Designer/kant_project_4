# 첫 공통 기준선

선택한 문서에서 나온 문항 전체를 같은 분할에 배정했다. 원본 train 후보의 문서 해시를 고정 시드로 정렬해 첫 20개 문서의 315문항을 개발에 배정했다. 나머지 445개 문서 5,517문항은 학습, 원본 test 후보 67개 문서 498문항은 첫 학습 전에 동결했다. 12월 4일 팀은 이 목록에서 [100문항으로 평가](../final/README.md)하기로 했다. 분할 간 문서 ID 및 지문 해시 중복은 0이다. 첫 학습 표본은 학습 문서당 1개씩 128문항이다.

## 개발 315문항 판정 기준

모델에 지정 원문을 제공한 뒤 문항마다 두 항목을 독립적으로 O/X 판정한다. 두 항목 모두 O인 문항만 통과로 집계한다. [전체 평가 기준](../../../docs/06-community-evaluation.md)

- **정확성** — 질문이 요구한 주체·조건·절차·순서·값을 맞히면 O다. 뜻이 같은 표현은 인정한다. 절차를 물었는데 날짜나 배경만 답하면 X다.
- **입력 근거** — 핵심 답과 부연 설명의 모든 사실 주장을 실제 입력 지문이 뒷받침하면 O다. 지문에 없는 조건이나 인과관계를 보태거나, 원문의 추정·해석을 확정된 사실이나 의무로 표현하면 X다.

**추정을 단정해 입력 근거 X를 준 사례** — `37937`은 SNS 전략 수립이라는 핵심 답은 맞았지만, 준비를 철저히 했던 것으로 “보인다”는 원문의 추정을 사실로 단정했다. `48683`은 공청회 개최 요건을 맞혔지만, 개최 시점에 관한 해석을 대체토론 이후에 개최해야 한다는 의무로 표현했다. 팀은 두 답변 모두 **정확성 O / 입력 근거 X**로 확정했다. [두 문항의 학습 전후 비교](team02-sft.md) · [23문항 최종 판정과 이유](https://docs.google.com/spreadsheets/d/1Zs_4jNFKvx3nEsENBl97c3NMzBchR-UDgN0jhaJdIj4/edit#gid=1092644090&range=X3:Z25)

## 기본 모델 315문항 실제 검수 과정

1. **공통 20문항을 사람이 검수했다.** 개발 문서마다 `common20-v1:` 뒤에 문항 ID를 붙여 UTF-8로 인코딩한 SHA-256 해시가 가장 작은 문항을 하나씩 골랐다. 팀원 3명의 독립 판정 60건을 Codex 예비 판정과 대조했다. 네 판정이 일치한 14문항은 그대로 집계하고, 이견이 있었던 6문항은 팀 합의로 이용석 검수자의 체크값을 채택했다. 두 기준 동시 통과는 17/20이었다. [선정 ID](common20-ids.txt) · [20문항 판정 결과와 이견](common20-results.md)
2. **에이전트 3개가 각각 나머지 295문항 전체를 독립 검수했다.** 총 885건의 판정을 비교해 두 항목 모두 세 에이전트가 일치한 272문항은 그대로 집계했다. 정확성 판정이 갈린 2문항과 입력 근거 판정이 갈린 21문항을 팀에 넘겼다. [불일치 23문항의 에이전트별 판정과 쟁점](https://docs.google.com/spreadsheets/d/1Zs_4jNFKvx3nEsENBl97c3NMzBchR-UDgN0jhaJdIj4/edit#gid=860712264&range=A300:F346)
3. **팀이 23문항의 최종 판정을 확정했다.** 팀원 3명이 O/O로 일치한 15문항을 먼저 확정하고, 의견이 갈린 8문항을 조율했다. 이 중 `48638`, `48651`, `48691`은 O/O, `8586`, `37937`, `48683`, `48697`, `57254`는 O/X로 확정했다(정확성 / 입력 근거 순). 23문항의 최종 결과는 **O/O 18건, O/X 5건**이다. [팀 최종 판정 시트](https://docs.google.com/spreadsheets/d/1Zs_4jNFKvx3nEsENBl97c3NMzBchR-UDgN0jhaJdIj4/edit#gid=1092644090&range=X3:Z25)

공통 20문항, 에이전트 일치 272문항, 팀 재검토 23문항을 합산한 기본 모델의 팀 확정 결과는 **정확성 296/315, 입력 근거 283/315, 동시 통과 270/315**다. 첫 SFT 모델의 동시 통과 278/315는 Codex 1차 판정이다. [모델별 결과와 판정 상태](team02-sft.md)

## 검색 결과

모든 검색 지문 2,933개를 Qwen 토크나이저 기준 최대 256토큰, 겹침 0으로 잘라 청크 6,204개를 색인했다. 제목과 본문의 어절·한글 음절 bigram으로 BM25를 계산하고 양수 점수 후보 상위 20개에서 5개를 채택했다. 개발 315문항에서 검색 Hit@5와 최종 입력 Hit가 모두 282/315(89.5%)였다. 평균 입력 1,332.9토큰, 최대 1,696토큰이었다. 주지표는 근거 지문의 일부가 실제 입력에 들어가는지 측정한다. 생성 답변의 정답률은 별도 평가한다.

## 재현 및 생성

저장소 루트에서 실행한다. 지정 모델의 토크나이저와 템플릿을 최초 한 번 내려받는다. 실제 채팅 템플릿에 수업 예제와 동일하게 enable_thinking=False를 적용한다.

```bash
mkdir -p outputs/qwen-tokenizer
for file in tokenizer.json tokenizer_config.json; do
  curl -fsSL --retry 2 "https://huggingface.co/unsloth/Qwen3-14B-unsloth-bnb-4bit/resolve/46105e245750aad3be7fd1d81c21cb03a0e438ed/$file" -o "outputs/qwen-tokenizer/$file"
done
uv run --group data-prep python -m scripts.freeze_splits
uv run python scripts/check_splits.py
uv run --group data-prep python -m research.evaluation.run_dev
uv run --group data-prep python -m research.training.prepare_first_sft
```

gold.jsonl은 지정 원문 입력, retrieved.jsonl은 검색 지문 입력이다. 두 파일 모두 outputs/dev-baseline에 생성한다. BASE 모델의 지정 원문 응답은 로컬 .env에 수업 Endpoint URL과 호출용 HF_TOKEN을 설정한 뒤 다음 명령으로 기록한다. 성공한 문항부터 저장하며 재호출 시 성공한 행은 건너뛴다. 같은 실행의 파일은 모델·분할·프롬프트·지문이 동일할 때 재사용한다.

```bash
uv run --group data-prep python -m research.evaluation.generate_dev --inputs gold --model qwen3-14b-base
```

로컬 FastAPI의 /answer와 달리 수업 vLLM Endpoint에는 /v1/chat/completions로 요청한다. 최종 평가 질문과 답은 반복 측정에 사용하지 않는다. [수업 FastAPI 실습](https://www.notion.so/4241698118388042919ae656f1c7d25a)

12월 1일 최초 생성 호출에서 공식 Endpoint가 HTTP 503을 반환했다. 수업 안내에 따르면 유휴 GPU의 재가동 중 같은 오류가 발생할 수 있다. 실행기는 요청당 최대 5분 동안 일시 오류를 재시도한다. 응답을 받지 못한 문항에는 모델 점수를 부여하지 않는다. [KANT 수업 운영 안내](https://2026kant.slack.com/archives/C0BBNNCS4BG/p1796008120103549)

## 기본 모델 응답

엔드포인트가 재가동된 뒤 지정 원문 조건으로 개발 315문항의 응답을 모두 저장했다. [문항별 질문·참조 답·모델 응답](base-gold.jsonl)에서 같은 ID로 학습 모델의 답을 대조할 수 있다. 동결된 개발 목록과 응답 ID 및 순서가 일치했고 중복 ID와 빈 응답은 0건이었다. 참조 답 문자열은 315건 모두 실제 입력에 포함됐다. 팀 검수에서 정확성은 296/315, 입력 근거는 283/315, 두 기준 동시 통과는 270/315였다. [첫 SFT 비교 결과와 판정 근거](team02-sft.md)

호출의 기본 동시성은 1이며 이번 재개 실행에는 `--workers 4`를 사용했다.
