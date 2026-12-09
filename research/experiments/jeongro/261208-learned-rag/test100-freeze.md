# test100 동결 기록 · 이정로 · `jeongro/261208-learned-rag`

final 100문항을 열기 전에 채택 설정을 고정한 기록이다. test 결과는 선정·설정 변경에 쓰지 않고, BM25와 채택 설정을 한 번씩만 돌린다(팀 계획 `docs/04-finance-legal-rag.md` 4절 4단계).

| 항목 | 기록 |
| --- | --- |
| 동결 시각 | 2026-12-08 18:53 KST (final을 열기 전) |
| 채택 설정 | 후보 A `rr/tuned_hybrid_rerank_rrf_k10_w2-w1`: 학습 임베딩(1 epoch) 하이브리드 → 학습 리랭커로 후보 20개 재정렬 → 1단계 순위와 가중 RRF(k=10, 1단계 가중치 2) → 상위 5조각 + 조각마다 같은 지문의 앞뒤 1조각을 입력에 넣음 |
| 선정 근거 | 팀 기준(PR #43, dev Hit@5 주지표) 1위: 310/315 (98.4%). 참고: 홀드아웃 Hit@5 753/780, 근거 충분 O(gpt-6-luna, 진단) dev 313/315·홀드아웃 765/780 |
| 비교 실행 | 팀 공통 `bm25` (공통 설정 그대로) |
| 실험 설정 `config.yaml` sha256 | `626e2374e7c0e9781d3dbe97d1407e4a933fe402527f766217d56e5ed5d415a3` |
| 공통 설정 `config/rag-research.yaml` sha256 | `bb0895ecba274521804f28e14e20ce6c02ea4a3bd3f843c758155905f4312f77` (PR #41). main `aa48365`의 `9f32243d…`와 검색값이 같고 판정기 줄만 다르다 |
| 학습 임베딩 `tuned/model/model.safetensors` sha256 | `83bee9a3662ff34fbd9c553be6e2e24fff60aa7b9a059439294a3cc45a684dda` |
| 학습 리랭커 `tuned-reranker/model/model.safetensors` sha256 | `18e9cbb2b74ddd6cd8ea8b0e398a4dbaa223054f51f1d93bbc654cfc61245182` |
| dev 결과 `rr/tuned_hybrid_rerank_rrf_k10_w2-w1/dev.jsonl` sha256 | `36d4283d7c4b8ad0a06e39bd5633afdc0b74690a1efea5f0d281436e82053b10` |
| 실험 코드 sha256(앞 16자리, 동결 시점 노트북) | `run_rag.py` c2e71f0b6c070b6b · `fuse_runs.py` 071db6149e875796 · `luna_fallback.py` 858debf14dfa78fe · `rag_data.py` 1b7f476f809a5d5d · `retrievers.py` 4f1c7d5a6dc1b99d · `service_packing.py` 2d484c8964e326a6 · `settings.py` 8ba6cde2532d27ec · `judge_sufficiency.py` 4a0e1e6291b25a6b · `env_key.py` 6e6126c2bf83b604 |
| test 때 바꾸는 것 | final 문항을 여는 옵션(`--sets final --i-confirm-frozen`)과 모델 입력 내보내기만 더한다. 검색·섞기·입력 조립 코드는 그대로 쓴다 |
| 판정 | 팀 판정기 `gpt-6-luna`(reasoning_effort low, strict JSON schema), 판정문 `sufficiency-v1`. 진단용이다 |

## test100 실행

- 2026-12-08 18:58~19:06 KST, `run_test100.bat`로 1회. BM25 Hit@5 96/100, 채택 99/100. 근거 충분 O(gpt-6-luna) BM25 96/100, 채택 100/100. 상세는 연구 스펙 5절.
