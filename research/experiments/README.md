# experiments

각자 SFT와 RAG 실험을 돌리는 개인 영역입니다. 자기 폴더의 변경도 [작업 규칙](../../docs/03-working-agreement.md#공용과-개인)에 따라 PR로 병합합니다. 다른 사람 폴더는 읽기만 합니다.

| 폴더 | 담당 | GitHub |
| --- | --- | --- |
| `changdong/` | 김창동 | @C-Designer |
| `yongseok/` | 이용석 | @ysl727727 |
| `wonho/` | 유원호 | @ho-yu |
| `jeongro/` | 이정로 | @jeongrolee-tech |

## RAG 실험

[독립 실행 템플릿](./_rag_template/README.md)을 개인 폴더에 복사하고 [공통 평가 기준](../../docs/rag-experiment-protocol.md)에 따라 개발 315문항 결과를 제출한다.

시작할 때 개인 실험 폴더 링크와 조건을 등록하고 완료 후 결과를 추가한다.

| 담당 / 실험 폴더 | 방식 · 자료 범위 | 상태 | Hit@5 /315 | 입력 Hit /315 | 결과 링크 |
| --- | --- | --- | ---: | ---: | --- |
| 팀 기준선 | BM25 · 공용 말뭉치 | 완료 | 282 | 282 | [개발 평가](../evaluation/dev/README.md) |

## SFT 실험 하나 = 폴더 하나

```
research/experiments/<이름>/<YYMMDD>-<짧은-설명>/     예: research/experiments/wonho/261201-r16-lr2e4/
├── design.md          실행 전 가설·판정 조건과 비교 대상을 기록한다
├── README.md          _template/README.md 를 복사해 채운다
├── config.yaml        _template/config.yaml 을 복사해 채운다
├── train.ipynb        Colab 학습 노트북 (출력에 토큰이 남지 않게 한다)
├── train_log.txt      스텝·손실 로그
└── dev_answers.jsonl  공용 개발 문항 전체에 대한 답변
```

새 실험은 [설계 양식](_template/design.md), [실행 설정](_template/config.yaml), [결과 양식](_template/README.md)을 같은 폴더에 복사합니다. 실행 전에 설계와 계획 설정을 커밋하고 결과에 그 SHA를 남깁니다. 기존 실험은 옮기거나 소급 작성할 필요가 없습니다. [결과 작성 예시](../evaluation/dev/team02-sft.md)

폴더 이름(`<이름>/<YYMMDD>-<짧은-설명>`)이 실험 ID입니다. 같은 ID를 세 곳에 씁니다.

- Hugging Face Hub 브랜치 이름
- Langfuse trace의 태그
- 비교표의 모델 버전 열

## 겹치지 않게 하는 규칙

1. **공용은 그대로 가져다 씁니다.** 분할(`data/splits/`), 프롬프트(`prompts/qa.yaml`), 생성 설정(`config/generation.yaml`)을 실험 폴더에서 복사해 고치지 않습니다. 바꿔야 하면 PR을 올립니다.
2. **학습에는 `train.jsonl` 문서만 씁니다.** 개발 문항은 버전 비교에만, 최종 평가 문항은 시연 버전 확정 뒤에만 엽니다.
3. **실험마다 무엇을 바꿨는지 한 가지를 적습니다.** 시작 전에 아래 현황표에 한 줄을 먼저 올려 같은 실험이 겹치지 않게 합니다.
4. **개발 문항은 전체를 돌립니다.** 일부만 돌린 결과는 다른 실험과 비교할 수 없습니다.
5. **모델 파일은 git에 올리지 않습니다.** 어댑터와 토크나이저는 Hub에, 저장소에는 커밋 SHA만 남깁니다.

## 실험 현황

12월 4일 팀 공유 기준으로 팀원들은 각자 다른 방법론으로 후속 SFT를 진행 중이다. 아래 수치는 결과가 기록된 모델만 포함한다. 각 담당자는 실험 ID, 방법론, 설정과 어댑터 리비전을 등록하고 동일한 지정 원문·QA 프롬프트·생성 설정으로 개발 315문항 결과를 남긴다. 팀은 첫 SFT와 후속 후보들의 정확성·입력 근거·동시 통과 수 및 악화 사례를 대조한 뒤 선택 이유와 시연 모델의 SHA를 기록한다. 최종 100문항은 후보 선택에 쓰지 않는다.

시작할 때 한 줄을 추가하고, 끝나면 결과를 채웁니다. (누구나 PR로 갱신합니다.)

| 실험 ID 또는 모델명 | 바꾼 것 | 판정 상태 | dev 동시 통과 (지정 원문) | Hub 커밋 |
| --- | --- | --- | --- | --- |
| `qwen3-14b-base` | 수업 기본 모델 | 팀 확정 | 270/315 | 해당 없음 |
| [`team02-sft`](../evaluation/dev/team02-sft.md) | 128문항 QLoRA | Codex 1차 판정 | 278/315 | `6b50826ce61b` |
