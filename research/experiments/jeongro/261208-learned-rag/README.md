# jeongro/261208-learned-rag

## 한 줄 요약
공통 기준 5개(PR #41)를 먼저 돌리고, 그 위에서 **임베딩을 train 문서로 학습**하고(후보 1), **리랭커로 후보 20개를 다시 세우고**(후보 2), **조각마다 맥락 문장을 붙인다**(후보 3). 실행마다 하나씩만 바꿔 같은 dev 315문항에서 비교한다. 설계·예측·결과는 [연구 스펙](rag-research-spec.md)에 있다.

## 결과 요약 (2026-12-08, 노트북 RTX 5060 8GB)
지문 단위라 Hit@5 = Recall@5다. 팀 채택 주지표는 Hit@5다(PR #43). **진단 지표 "근거 충분 O"는 `gpt-6-luna` + `sufficiency-v1` 판정**이다(공통 초안 gpt-4.1-mini는 이 OpenAI 프로젝트에서 403이라 못 씀, 팀 판정기 확정 전 참고값). "정답 구절 입력"은 정답 구절이 실제 모델 입력에 통째로 들어간 문항 수(대리 지표)다.

| 실행 | dev 근거 충분 O | 홀드아웃 근거 충분 O | dev Hit@5 | dev 정답 구절 입력 | 홀드아웃 Hit@5 | 홀드아웃 정답 구절 입력 | p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` (공통) | 275 (87.3%) | 676 (86.7%) | 282 (89.5%) | 258 | 705 (90.4%) | 652 | 0.12s |
| `hybrid_rerank` (공통 최고) | 298 (94.6%) | 735 (94.2%) | 298 (94.6%) | 282 | 740 (94.9%) | 708 | 1.47s |
| `tuned_hybrid` | 302 (95.9%) | 730 (93.6%) | 305 (96.8%) | 290 | 741 (95.0%) | 703 | 0.07s |
| `tuned_hybrid_rerank_rrf_k10_w2` | 304 (96.5%) | 743 (95.3%) | 309 (98.1%) | 298 | 751 (96.3%) | 717 | 1.41s |
| **위 + 앞뒤 붙이기 (`-w1`, 잠정 채택)** | **313 (99.4%)** | **763 (97.8%)** | **309 (98.1%)** | **309** | **751 (96.3%)** | **751** | 1.41s |
| 후보 A: 학습 리랭커 + 섞기 + 앞뒤 붙이기 (`rr/…k10_w2-w1`) | 판정 전 | 판정 전 | **310 (98.4%)** | 310 | 753 (96.5%) | 753 | 1.35s |
| 후보 B: 학습 리랭커 + 앞뒤 붙이기 (`rr/tuned_hybrid_rerank-w1`) | 판정 전 | 판정 전 | 309 (98.1%) | 309 | **758 (97.2%)** | **758** | 1.35s |

**test100(final, 동결 뒤 1회):** 후보 A 동결(dev Hit@5 310). Hit@5 BM25 96/100 → 채택 99/100, 근거 충분 O(gpt-6-luna) 96 → 100. 상세·sha는 [연구 스펙](rag-research-spec.md) 5절과 [동결 기록](test100-freeze.md).

overlap 32와 GPT-6 Luna 검수 폴백도 비교했지만 최고 조합보다 낮았다(연구 스펙 4절).

## 파일
- `config.yaml`: 공통 설정 sha256, 내 실행 5개, 임베딩 학습 값, 맥락 문장 값.
- `settings.py`: 두 설정을 읽고 실행 목록을 만든다. 공통 설정 sha256이 다르면 멈춘다.
- `rag_data.py`: 조각(팀 `chunks()` 그대로, 지문 안 글자 위치 포함), train·dev 문항, 홀드아웃 분할, 임베딩 학습 묶음.
- `retrievers.py`: BM25, 임베딩 검색, RRF, Qwen3 리랭커.
- `service_packing.py`: 서비스 `ReplyModel.pack`을 그대로 불러 입력을 만들고, 근거가 들어갔는지 센다.
- `run_rag.py`: 실행 × 문항 묶음을 돌려 문항별 결과·요약표·환경 기록을 쓴다.
- `train_embedding.py`: 후보 1 학습. 8GB GPU는 `--memory-profile laptop_8gb`(Adafactor·gradient checkpointing·미니 배치 8).
- `fuse_runs.py`: 리랭커 실행과 그 1단계 실행의 결과 파일로 두 순위를 섞은 실행을 만든다(모델 없이). 온라인 실행의 `first_stage_fusion`과 같은 함수다.
- `judge_sufficiency.py`: 주지표 판정기(공통 초안 gpt-4.1-mini). 실행 이름·지정 지문 ID를 숨기고, 같은 입력은 캐시로 다시 쓴다. `--dry-run`으로 호출 수부터 센다.
- `endpoint.py`, `contextualize_chunks.py`: 후보 3 맥락 문장 만들기(OpenAI 호환 엔드포인트).
- `rewrite_query.py`: 서비스용 대화 질의 재작성. dev 비교에는 쓰지 않는다(공통값 `rewrite: false`).
- `run_colab.ipynb`: Colab L4에서 위 순서를 실행한다.
- `luna_fallback.py`: GPT-6 Luna 검수 폴백(채택 안 함)과 앞뒤 붙이기 입력(`--skip-luna`)을 기존 결과 파일로 만든다.
- `train_reranker.py`: 리랭커 학습(임베딩과 같은 학습용 문서, 학습한 하이브리드 후보에서 오답).
- `export_inputs.py`: test100 제출용 모델 입력(Base/SFT 공통 검색 입력)과 sha 기록.
- `env_key.py`: `.env`에서 `OPENAI_API_KEY`만 읽는다(값은 출력하지 않음).
- 테스트: `tests/test_learned_rag.py` (31개, 모델·API 없이 돈다)

## 지표
- **주지표(근거 충분 O/X)는 팀 판정기가 매긴다.** 문항별 결과 파일의 `packed` 칸에 실제 입력에 들어간 근거(제목·본문·잘림)가 그대로 있다.
- 판정기 전에는 **대리 지표**로 후보를 추린다. 정답 지문 안의 정답 구절이 실제 입력에 통째로 들어갔는지 센다. 지정 지문 밖의 근거는 못 센다.
- Hit@5, 입력 ID Hit, Hit@1, 후보 Hit@20, 검색 p50/p95(질문 하나씩, 데운 뒤, 입력 조립 제외)를 함께 남긴다.

## 실행 (저장소 루트)
PR #41 브랜치(`config/rag-research.yaml`이 있는 커밋) 위에서 돌린다. Windows는 `python -X utf8`로 돌리고, `--prompt`에 LF 사본(`git show HEAD:prompts/community.yaml > community-v5.yaml`)을 넘긴다.

```bash
# 0) 공통 기준 5개 (GPU 권장. bm25만은 CPU로 1분)
python -m research.experiments.jeongro.261208-learned-rag.run_rag --runs bm25 dense hybrid dense_rerank hybrid_rerank --sets dev holdout
# 1) 후보 1: 학습 묶음 만들기(CPU 3분) → 학습(L4)
python -m research.experiments.jeongro.261208-learned-rag.rag_data
python -m research.experiments.jeongro.261208-learned-rag.train_embedding --out-dir outputs/rag/jeongro-261208-learned-rag/tuned --triplets-sha256 67668bb04a97cbe374a7cc878fc6cccf1a6dfa273c63c8570d592a4104212fe7
python -m research.experiments.jeongro.261208-learned-rag.run_rag --runs tuned_dense tuned_hybrid tuned_hybrid_rerank --sets dev holdout --tuned-model outputs/rag/jeongro-261208-learned-rag/tuned/model
# 2) 후보 3: 맥락 문장(엔드포인트, 끊기면 다시 실행) → 맥락 글로 학습 → 실행
python -m research.experiments.jeongro.261208-learned-rag.contextualize_chunks
python -m research.experiments.jeongro.261208-learned-rag.train_embedding --out-dir outputs/rag/jeongro-261208-learned-rag/tuned-contextual --chunk-contexts outputs/rag/jeongro-261208-learned-rag/chunk-contexts.jsonl
python -m research.experiments.jeongro.261208-learned-rag.run_rag --runs context_bm25 context_tuned_hybrid_rerank --sets dev holdout --tuned-contextual-model outputs/rag/jeongro-261208-learned-rag/tuned-contextual/model --chunk-contexts outputs/rag/jeongro-261208-learned-rag/chunk-contexts.jsonl
```

```bash
# 3) 섞기 실행 (모델 없이, 결과 파일로)
python -m research.experiments.jeongro.261208-learned-rag.fuse_runs --run tuned_hybrid_rerank_rrf --first-stage tuned_hybrid --reranked tuned_hybrid_rerank --runs-dir outputs/rag/jeongro-261208-learned-rag/runs --sets dev holdout
# 4) 주지표 판정 (OPENAI_API_KEY 필요. 먼저 --dry-run으로 호출 수 확인)
python -m research.experiments.jeongro.261208-learned-rag.judge_sufficiency --runs-dir outputs/rag/jeongro-261208-learned-rag/runs --runs bm25 hybrid_rerank tuned_hybrid tuned_hybrid_rerank_rrf --sets dev --dry-run
```

8GB GPU 주의: 0.6B 모델 하나가 float32로 2.4GB다. 한 프로세스에 임베딩 둘과 리랭커를 함께 올리면 Windows가 공유 메모리로 넘겨 멈춘 듯 느려진다(2026-12-08 노트북에서 겪음). 실행기는 임베딩 모델을 한 번에 하나만 올린다.

끝난 실행의 결과 파일은 다시 계산하지 않는다(`--force`로 다시). 요약표는 매번 그 자리의 실행만으로 다시 만든다. 전부 모은 표가 필요하면 마지막에 `--runs`를 빼고 한 번 더 돌린다(계산 없이 요약만 새로 쓴다. 이때 학습 모델·맥락 파일 인자도 함께 넘긴다).

## 무료 점검 기록 (2026-12-08, 클라우드 CPU)
돈이 드는 실행(Colab L4, 엔드포인트) 전에 확인한 것과 못 한 것이다.

| 확인한 것 | 결과 |
| --- | --- |
| BM25 dev 재현 | Hit@5 282, 입력 ID Hit 282, 평균/최대 입력 1,930.5/2,300, 잘림 0. 공통 계획 표와 같다 |
| 팀 BM25 순위 파일과 대조 | dev 앞 30문항의 상위 5개 지문 순서가 `bm25-per-query.jsonl`과 같다(테스트) |
| 공통 입력 sha256 | 코퍼스·dev·배정표·v5·토크나이저·공통 설정 모두 PR #41 값과 같다 |
| 리랭커 입력 형식 | 디코딩한 입력이 모델 카드 형식과 글자까지 같다. 1,024토큰 넘는 문서는 끝을 자르고 접미 토큰을 지킨다. 왼쪽 패딩 |
| 리랭커 마지막 자리만 계산 | 전체 계산과 점수 차이 0.0. 작은 모델 CPU에서 질문당 약 2초 → 0.13초 |
| 임베딩 입력 | 질문 앞머리가 `Instruct: …\nQuery:질문`(모델 카드와 같음). 혼자 넣든 묶어 넣든 같은 벡터(cos 1.0). 512토큰에서 자름 |
| 끝까지 돌리기 | 무작위 초기화한 작은 Qwen3(같은 토크나이저)로 학습 3스텝 → 저장 → 불러오기 → 13개 실행 전부, dev·홀드아웃, 오류 0 |
| 맥락 문장 만들기 | 가짜 엔드포인트로 6,204조각: 첫 요청 503 → 다시 시도 성공, 끊고 이어 하기(50 → 나머지 6,154) 중복 0, 여러 줄 답은 한 줄로 |
| 테스트 | 20개 통과 |

| 못 한 것 | 이유 / 확인 방법 |
| --- | --- |
| 실제 Qwen3-Embedding·Reranker 품질·지연 | 이 환경은 Hugging Face 접속이 막혀 모델을 못 받았다. Colab 1절 셀이 리비전을 고정해 받는다 |
| 실제 Qwen3-Embedding 토크나이저의 끝 토큰 처리 | 작은 모델은 14B 토크나이저를 썼다. sentence-transformers가 모델 저장소 설정을 그대로 쓰므로 같을 것으로 본다(추정) |
| 임베딩 학습 메모리(L4, 배치 64·미니 16·512토큰) | 추정으로는 충분하다(0.6B, float32 가중치 + Adam 약 10GB). OOM이면 `mini_batch_size`를 8로 줄인다 |
| 수업 Endpoint로 맥락 문장 6,204개 | 엔드포인트 사용량이 든다. `--limit 20`으로 문장 품질을 먼저 본다 |
| Windows 로컬 실행 | 확인 불가. `-X utf8`과 `--prompt` LF 사본으로 돌린다 |
