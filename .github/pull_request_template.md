## 무엇을 바꿨나요

## 공용 영역 변경 여부
- [ ] `data/splits/` (분할·평가 문항) — 최종 평가 문항은 학습 시작 뒤에는 바꾸지 않습니다
- [ ] `prompts/`, `config/` (프롬프트·생성 설정) — 바꾸면 이전 비교 결과를 다시 돌려야 합니다
- [ ] `src/` (서비스 코드)
- [ ] `research/evaluation/` (평가 코드·비교표)
- [ ] `research/training/` (공통 학습 코드·노트북)
- [ ] 해당 없음

## 확인
- [ ] `uv run python scripts/check_splits.py` 통과 (분할을 건드렸을 때)
- [ ] 토큰·개인정보가 코드, 로그, 노트북 출력에 없습니다
