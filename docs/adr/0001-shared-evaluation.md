# ADR-0001 · 팀 공용 분할과 동일 입력으로 SFT를 비교한다

채택 · 2026-11-27 결정, 12-01 분할 동결 · 기존 결정의 소급 기록

## 당시 문제

개인별 Colab 실험의 점수 차이가 학습 때문인지, 다른 문항이나 검색 결과 때문인지 구분해야 했다.

## 결정

팀 저장소에 문서 단위 train·dev·final 분할을 보관한다. train만 학습에 쓰고 dev에서는 같은 질문·지정 원문·QA 프롬프트·생성 설정으로 비교한다. 최종 평가는 설정 동결 뒤 별도로 진행한다.

## 영향과 재검토 조건

공용 조건이 바뀌면 이전 점수와 직접 비교할 수 없다. 재실행 범위를 기록한다. 첫 SFT의 판정과 검수 절차는 [평가 프로토콜](../evaluation/first-sft-adoption.md)을 따른다.

## 원래 근거와 현행 확인

[초기 공용 실험 규칙](https://github.com/C-Designer/kant_project_4/commit/4d62335bbe696579d1cdac76ddda09c42f4e3c69) · [분할 동결과 기준선](https://github.com/C-Designer/kant_project_4/commit/58452c13804c5e6d58d37ca724ccbaf329833133) · [분할 검증 테스트](../../tests/test_frozen_baselines.py) · [Notion 과제 발제 · 학습 전후 비교 요건](https://app.notion.com/p/teamsparta/4-Fine-tuning-4252dc3ef51480dca55ce271fbc903d8#4252dc3ef51480088e75f3ef0ecaaed9) · [팀 분할 확정 공지](https://2026kant.slack.com/archives/C0CLHMV4WFL/p1796130497244169)
