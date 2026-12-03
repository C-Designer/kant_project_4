# 문서 색인

바꾸려는 내용에 맞춰 아래 원본을 먼저 고친다. 루트 [README](../README.md)는 실행 안내와 제출용 요약을 제공한다.

## 새 문서를 언제 쓰는가?

| 상황 | 작성할 문서 |
| --- | --- |
| 팀이 되돌리기 어려운 기술 선택을 했고 대안과 이유를 남겨야 한다. | [ADR 작성 안내](adr/README.md)에 따라 [ADR 템플릿](adr/_template.md)을 복사한다. |
| 사용자가 관찰할 동작, 예외 또는 완료 기준을 합의해야 한다. | 기존 기능이면 해당 명세를 갱신한다. 새 기능이면 [기능 명세 템플릿](features/_template.md)을 같은 폴더에 복사한다. [삭제 명세](features/community-deletion.md)가 예시다. |
| 어느 방식이 나은지 아직 측정해야 한다. | 실행 전에 [실험 설계 양식](../research/experiments/_template/design.md)을 작성한다. 결과를 근거로 아키텍처를 결정하면 ADR에서 해당 실험을 연결한다. |

SSOT는 각 주제의 기준이 되는 원본을 뜻한다. 예를 들어 삭제 후 사용자에게 보일 내용은 기능 명세에서 관리하고, 저장 방식의 선택 이유는 ADR에서 관리한다. 두 문서가 필요한 변경은 서로 링크하고, 본문은 각 원본에서 한 번만 고친다.

## 주제별 원본

| 알고 싶은 것 | 원본과 쓰임 |
| --- | --- |
| 과제에서 요구하는 것은 무엇인가? | [과제 분석](01-assignment-brief.md)에서 범위와 제출물을 확인한다. |
| 지금 적용되는 작업 규칙은 무엇인가? | [작업 규칙](03-working-agreement.md)을 따른다. 과거 합의와 당시 미정 항목은 [기존 결정표](02-decisions.md)에서 확인한다. |
| 현재 게시판에서 어떤 기능을 쓸 수 있는가? | [서비스 기능 명세 목록](features/README.md)에서 기능별 동작, 예외, 구현 근거를 확인한다. 구현 순서는 [MVP 계획](07-mvp-plan.md)에 남아 있다. |
| 현재 채택한 기술 방식과 그 이유는 무엇인가? | [현행 ADR 목록](adr/README.md#현행-결정)에서 당시 결정과 구현 근거를 함께 확인한다. |
| 첫 SFT 모델을 채택할 수 있는가? | [첫 SFT 채택 기준](evaluation/first-sft-adoption.md)으로 판정한다. [모델별 측정 결과](../research/evaluation/dev/team02-sft.md)에서 수치와 검수 상태를 확인한다. |
| 서비스 답글과 검색은 어떻게 평가하는가? | [페르소나 답글 검수](06-community-evaluation.md#서비스-평가)와 [RAG 실험](04-finance-legal-rag.md)을 각각 참조한다. |
| 실험을 어디서 시작하는가? | [실험 규칙과 현황](../research/experiments/README.md)에서 ID를 정하고 [사전 설계 양식](../research/experiments/_template/design.md)을 채운다. |
| 실제로 사용한 입력과 설정은 무엇인가? | [데이터 분할](../data/splits/), [QA 프롬프트](../prompts/qa.yaml), [생성 설정](../config/generation.yaml)의 실행 시점 리비전을 참조한다. |
