"""wonho tv2 기반 DPO 학습용 입력(dpo_inputs.jsonl)을 만든다.

저장소 루트에서 실행한다.
    python -X utf8 -m research.experiments.yongseok.261209-dpo-tv2.build_dpo_inputs

규칙:
- 공용 학습 문항 research/training/shared-sft-ids.jsonl(1,658문항)과
  research/training/community-personas.jsonl 배정표만 사용한다.
- dev/final 분할 문서·문항이 1건이라도 섞이면 즉시 중단한다.
- 예외 페르소나(dry_joker, claim_checker)를 제외한 일반 6종(scored=True, 1,244문항)만 남긴다.
- 기본값은 tv2(RAFT same_doc)와 같은 입력 분포: 정답 지문 + 같은 문서 BM25 방해 지문 최대 3개
  (정답 구절이 든 지문 제외, 문항별 결정적 셔플). --gold-only 옵션으로 정답 지문만 쓸 수도 있다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from rank_bm25 import BM25Okapi

from research.evaluation import community_inputs
from research.evaluation.run_dev import terms
from scripts.freeze_splits import DATA, read_rows

SHARED_TRAIN_IDS = Path("research/training/shared-sft-ids.jsonl")
TRAIN_PERSONAS = Path("research/training/community-personas.jsonl")
TRAIN_SPLIT = Path("data/splits/train.jsonl")
DEV_SPLIT = Path("data/splits/dev.jsonl")
FINAL_SPLIT = Path("data/splits/final.jsonl")
DEFAULT_OUT = Path("outputs/dpo-tv2/dpo_inputs.jsonl")
SHUFFLE_SALT = "dpo-tv2-v1:"
MAX_DISTRACTORS = 3
MAX_INPUT_TOKENS = community_inputs.MAX_INPUT_TOKENS  # 3584


def _load_tokenizer_counter():
    """고정 토크나이저가 있으면 정확한 토큰 수 계산 함수를, 없으면 None을 돌려준다."""
    try:
        from research.evaluation.run_dev import Inputs

        inputs = Inputs()
        return inputs.length
    except Exception:
        return None


def _build_same_doc_distractors(
    question: dict,
    doc_passages: list[dict],
    max_distractors: int,
) -> list[dict]:
    """같은 문서(doc_id) 안에서 정답 지문·정답 구절이 든 지문을 제외한 BM25 상위 방해 지문을 고른다."""
    gold_cid = question["context_id"]
    answer_text = (question.get("answer_text") or "").strip()
    candidates = [
        p
        for p in doc_passages
        if p["context_id"] != gold_cid and (not answer_text or answer_text not in p["context"])
    ]
    if not candidates or max_distractors <= 0:
        return []
    tokenized = [terms(p["doc_title"] + " " + p["context"]) for p in candidates]
    bm25 = BM25Okapi(tokenized)
    scores = bm25.get_scores(terms(question["question"]))
    ranked = sorted(range(len(candidates)), key=lambda i: (-float(scores[i]), i))
    return [candidates[i] for i in ranked[:max_distractors]]


def build_dpo_input_rows(
    *,
    prompt_path: Path = community_inputs.PROMPT,
    gold_only: bool = False,
    max_distractors: int = MAX_DISTRACTORS,
    include_unscored: bool = False,
    token_counter=None,
) -> tuple[list[dict], dict]:
    """DPO 후보 생성용 입력 행 목록과 요약을 만든다."""
    prompt = community_inputs.load_prompt(prompt_path)

    train_split_rows = read_rows(TRAIN_SPLIT)
    dev_split_rows = read_rows(DEV_SPLIT)
    final_split_rows = read_rows(FINAL_SPLIT)

    allowed_qids = {r["question_id"] for r in train_split_rows}
    allowed_doc_ids = {r["doc_id"] for r in train_split_rows}
    forbidden_qids = {r["question_id"] for r in dev_split_rows} | {r["question_id"] for r in final_split_rows}
    forbidden_doc_ids = {r["doc_id"] for r in dev_split_rows} | {r["doc_id"] for r in final_split_rows}

    if allowed_doc_ids & forbidden_doc_ids:
        raise ValueError("train/dev/final 문서 ID가 겹친다")

    shared_ids = [r["id"] for r in read_rows(SHARED_TRAIN_IDS)]
    persona_rows = read_rows(TRAIN_PERSONAS)
    if [r["question_id"] for r in persona_rows] != shared_ids:
        raise ValueError("shared-sft-ids.jsonl과 community-personas.jsonl 순서가 다르다")
    persona_by_id = {r["question_id"]: r for r in persona_rows}

    questions_by_id = {r["id"]: r for r in read_rows(DATA / "train_candidates.jsonl")}
    corpus_rows = read_rows(DATA / "corpus.jsonl")
    corpus_by_cid = {r["context_id"]: r for r in corpus_rows}
    passages_by_doc: dict[str, list[dict]] = defaultdict(list)
    for row in corpus_rows:
        if row["doc_id"] in allowed_doc_ids:
            passages_by_doc[row["doc_id"]].append(row)

    rows: list[dict] = []
    skipped_over_budget = 0
    distractor_counts: Counter[int] = Counter()
    gold_sid_counts: Counter[str] = Counter()
    persona_counts: Counter[str] = Counter()

    for qid in shared_ids:
        if qid not in allowed_qids or qid in forbidden_qids:
            raise ValueError(f"train 분할 밖 문항이 포함됐다: {qid}")
        prow = persona_by_id[qid]
        if not include_unscored and not prow["scored"]:
            continue

        q = questions_by_id[qid]
        if q["doc_id"] not in allowed_doc_ids or q["doc_id"] in forbidden_doc_ids:
            raise ValueError(f"train 분할 밖 문서가 포함됐다: {q['doc_id']}")

        gold_doc = corpus_by_cid[q["context_id"]]
        distractors = (
            []
            if gold_only
            else _build_same_doc_distractors(q, passages_by_doc[q["doc_id"]], max_distractors)
        )

        # 길이가 3,584토큰을 넘으면 방해 지문을 뒤에서부터 줄인다(지문 본문은 자르지 않는다).
        chosen_msgs = None
        chosen_passages = None
        chosen_n_tokens = None
        while True:
            bundle = [gold_doc] + distractors
            rng = random.Random(hashlib.sha256((SHUFFLE_SALT + qid).encode("utf-8")).hexdigest())
            rng.shuffle(bundle)
            passages = [(d["doc_title"], d["context"]) for d in bundle]
            msgs = community_inputs.messages(prompt, prow["persona"], q["question"], passages)
            n_tokens = token_counter(msgs) if token_counter is not None else None
            if n_tokens is None or n_tokens <= MAX_INPUT_TOKENS:
                chosen_msgs = msgs
                chosen_passages = bundle
                chosen_n_tokens = n_tokens
                break
            if distractors:
                distractors.pop()
            else:
                skipped_over_budget += 1
                break

        if chosen_msgs is None or chosen_passages is None:
            continue

        gold_index = next(i for i, d in enumerate(chosen_passages, 1) if d["context_id"] == q["context_id"])
        gold_sid = f"S{gold_index}"
        evidence_meta = [
            {
                "id": f"S{i}",
                "context_id": d["context_id"],
                "title": d["doc_title"],
                "is_gold": d["context_id"] == q["context_id"],
            }
            for i, d in enumerate(chosen_passages, 1)
        ]

        rows.append(
            {
                "id": qid,
                "doc_id": q["doc_id"],
                "context_id": q["context_id"],
                "persona": prow["persona"],
                "scored": prow["scored"],
                "question": q["question"],
                "answer_text": q["answer_text"],
                "gold_sid": gold_sid,
                "num_distractors": len(chosen_passages) - 1,
                "input_tokens": chosen_n_tokens,
                "evidence_meta": evidence_meta,
                "messages": chosen_msgs,
            }
        )
        distractor_counts[len(chosen_passages) - 1] += 1
        gold_sid_counts[gold_sid] += 1
        persona_counts[prow["persona"]] += 1

    summary = {
        "total_rows": len(rows),
        "skipped_over_budget": skipped_over_budget,
        "gold_only": gold_only,
        "max_distractors": 0 if gold_only else max_distractors,
        "include_unscored": include_unscored,
        "persona_counts": dict(sorted(persona_counts.items())),
        "distractor_counts": {str(k): v for k, v in sorted(distractor_counts.items())},
        "gold_sid_counts": dict(sorted(gold_sid_counts.items())),
        "prompt_sha256": community_inputs.PROMPT_SHA256,
        "tokenized": token_counter is not None,
    }
    if token_counter is not None and rows:
        toks = [r["input_tokens"] for r in rows]
        summary["mean_input_tokens"] = round(sum(toks) / len(toks), 1)
        summary["max_input_tokens"] = max(toks)
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build train-only DPO input prompts for tv2")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--prompt", type=Path, default=community_inputs.PROMPT)
    parser.add_argument("--gold-only", action="store_true", help="정답 지문 1개만 넣고 방해 지문을 뺀다")
    parser.add_argument("--max-distractors", type=int, default=MAX_DISTRACTORS)
    parser.add_argument("--include-unscored", action="store_true", help="전항록·철민 포함(기본값은 제외)")
    args = parser.parse_args()

    token_counter = _load_tokenizer_counter()
    rows, summary = build_dpo_input_rows(
        prompt_path=args.prompt,
        gold_only=args.gold_only,
        max_distractors=args.max_distractors,
        include_unscored=args.include_unscored,
        token_counter=token_counter,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    community_inputs.write_jsonl(args.output, rows)
    summary["output"] = str(args.output)
    summary["output_sha256"] = community_inputs.sha256(args.output)
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
