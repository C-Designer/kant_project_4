# ADR-0004 · 배포 게시판과 AI 답글 작업을 PostgreSQL과 큐로 연결한다

폐기 · 2026-12-11 · Vercel 배포를 내리고 로컬 SQLite·작업자 스레드로만 실행한다.

(원래 기록) 채택 · 2026-12-03 · 기존 결정의 소급 기록

## 당시 문제

글을 먼저 저장하고 여러 페르소나의 모델 호출이 끝나는 대로 댓글을 표시해야 한다. 로컬 단일 프로세스 구성을 배포 환경에서도 그대로 쓸 수는 없다.

## 결정

Vercel에서는 게시글과 페르소나별 작업을 PostgreSQL의 한 트랜잭션에 기록하고 Vercel Queues 구독자가 답글을 생성한다. Preview와 Production은 별도 DB를 쓴다. SQLite와 로컬 작업자는 개발용으로 유지한다.

## 영향과 재검토 조건

재전달 시 같은 답글이 두 번 저장되지 않아야 한다. 운영 시연은 연결 확인까지이며 모델 품질 채택의 증거로 사용하지 않는다. 지연 원인과 개선은 [후속 이슈](https://github.com/C-Designer/kant_project_4/issues/23)에 남아 있다.

## 원래 근거와 현행 확인

[저장소·큐 구현](https://github.com/C-Designer/kant_project_4/commit/5ab4477f1d88f7a57c6d6dadc4a7cdc2a016a535) · [운영 검증 기록](https://github.com/C-Designer/kant_project_4/commit/2b31ce37eaee74e005c17fb827e5cb21b6055703) · [재전달 테스트](../../tests/test_queue_reply.py) · [튜터 모델 배포와 게시판 연결 보고](https://2026kant.slack.com/archives/C0CLHMV4WFL/p1796229312510109)
