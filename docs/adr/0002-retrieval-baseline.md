# ADR-0002 · 금융·법률 절차 MRC를 사용하고 BM25로 검색을 시작한다

채택 · 2026-11-27 검색 기준선, 12-01 데이터 전환 · 기존 결정의 소급 기록

## 당시 문제

절차형 질문과 원문 근거가 함께 필요했다. 행정 PDF 수집·정제 경로에서 금융·법률 절차 문항과 지문을 제공하는 데이터셋으로 전환했다.

## 결정

finance-legal-mrc 지문을 검색 대상으로 삼고 BM25를 첫 기준선으로 사용한다. 별도의 임베딩 모델이나 벡터 저장소 없이 검색을 재현할 수 있다.

## 영향과 재검토 조건

다른 검색기를 비교할 때도 같은 질문에서 근거가 검색되고 실제 모델 입력에 남았는지 측정한다. 벡터·하이브리드·리랭킹은 [실험 후보](../04-finance-legal-rag.md)다.

## 원래 근거와 현행 확인

[데이터 전환](https://github.com/C-Designer/kant_project_4/commit/b3ff15ba27ae75df22f8cf179886f805a0bf4312) · [첫 BM25 측정](https://github.com/C-Designer/kant_project_4/commit/58452c13804c5e6d58d37ca724ccbaf329833133) · [서비스 검색 구현](../../src/dead_community/rag/service.py) · [팀 데이터 전환 공지](https://2026kant.slack.com/archives/C0CLHMV4WFL/p1796128440142369) · [BM25 기준선 공유](https://2026kant.slack.com/archives/C0CLHMV4WFL/p1796130497244169)
