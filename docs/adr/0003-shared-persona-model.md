# ADR-0003 · 공통 도메인 모델에 역할별 지시문을 적용한다

채택 · 2026-12-01 · 기존 결정의 소급 기록

## 당시 문제

같은 절차 질문에 근거를 유지하면서 여러 커뮤니티 참여자가 다른 방식으로 설명해야 했다. 기획 과정에서 페르소나별 학습도 검토했다.

## 결정

첫 버전은 공통 도메인 SFT 모델에 선택된 역할의 지시문을 결합한다. 지정 원문 QA의 모델 채택과 대화 속 역할·맥락 평가는 분리한다.

## 영향과 재검토 조건

모델 하나를 복원하고 배포할 수 있다. 다만 QA 개선만으로 서비스 답글의 품질을 판단할 수 없어 [별도 검수](../06-community-evaluation.md#서비스-평가)가 필요하다. 역할과 말투의 현행 원본은 [서비스 프롬프트](../../prompts/community.yaml)다.

## 원래 근거와 현행 확인

[Slack의 게시판 기획](https://2026kant.slack.com/archives/C0CLHMV4WFL/p1796125372165649) · [기획 경위가 정리된 Codex 대화](codex://threads/01a239b7-e7f6-7a80-9f5f-368267461036) · [공통 모델 전략 확정](https://github.com/C-Designer/kant_project_4/commit/1d31b5118179cf6397e8ba39f6ad36f9923412e4) · [서비스 평가 배정 변경](https://github.com/C-Designer/kant_project_4/commit/778791fe9a94028e44927bea3ea231fdf1016ffd) · [SFT 채택과 서비스 평가를 구분한 팀 공지](https://2026kant.slack.com/archives/C0CLHMV4WFL/p1796170888505899)
