"""on-policy tv2 후보들로부터 발제문 기준에 맞는 DPO 선호쌍(chosen/rejected)을 만든다.

발제문 5장 기준:
- 단순 말투·길이·정중함 차이만 있는 쌍은 제외한다.
- 원문 근거·핵심 조건·정확한 [S#] 인용 유무로 우열이 명확히 갈리는 쌍만 채택한다.
- chosen과 rejected 모두 커뮤니티 말투를 유지해, DPO가 말투가 아닌 '정확성·입력 근거'만 학습하게 한다.

저장소 루트에서 실행:
    python -X utf8 -m research.experiments.yongseok.261209-dpo-tv2.pair_filter \
        --inputs outputs/dpo-tv2/dpo_inputs.jsonl \
        --candidates outputs/dpo-tv2/candidates_shard0.jsonl outputs/dpo-tv2/candidates_shard1.jsonl \
        --out-dir outputs/dpo-tv2/pairs
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from research.evaluation.community_inputs import sha256, write_jsonl
from scripts.freeze_splits import read_rows

CIT_RE = re.compile(r"\[S(\d+)\]")
NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")
FOREIGN_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
FORMAL_END_RE = re.compile(r"(?:습니다|입니다|됩니다|합니다|하세요|해요|예요|이에요|네요|군요|십시오|드릴게요)[.!?~]*$")
THINK_RE = re.compile(r"</?think>", re.I)
NOT_FOUND_RE = re.compile(r"(?:명시되어\s*있지\s*않|찾을\s*수\s*없|확인할\s*수\s*없|나와\s*있지\s*않|적혀\s*있지\s*않)")


def _norm_chars(text: str) -> str:
    return re.sub(r"[^0-9a-z가-힣]", "", text.lower())


def char_bigrams(text: str) -> set[str]:
    cleaned = _norm_chars(text)
    if len(cleaned) < 2:
        return {cleaned} if cleaned else set()
    return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}


def answer_recall(answer: str, reference: str) -> float:
    ref_bg = char_bigrams(reference)
    if not ref_bg:
        return 1.0
    ans_bg = char_bigrams(answer)
    return len(ref_bg & ans_bg) / len(ref_bg)


def extract_citations(text: str) -> list[str]:
    return [f"S{m}" for m in CIT_RE.findall(text)]


def extract_numbers(text: str) -> set[str]:
    # [S1] 같은 인용 번호는 숫자 검사에서 제외한다.
    stripped = CIT_RE.sub("", text)
    return {n.replace(",", "") for n in NUM_RE.findall(stripped)}


def is_formal_style(text: str) -> bool:
    """합쇼체/해요체 등 커뮤니티 반말이 아닌 공식 문체인지 확인한다."""
    stripped = CIT_RE.sub("", text).strip()
    return bool(FORMAL_END_RE.search(stripped))


def _strip_parens(text: str) -> str:
    return re.sub(r"\([^)]*\)", " ", text)


def _content_words(text: str) -> set[str]:
    """2글자 이상 한글/영문 핵심 어절 토큰을 뽑는다(단순 조사·의역 오탐 방지용)."""
    words = re.findall(r"[가-힣a-z]{2,}", _strip_parens(text).lower())
    stop = {
        "통해",
        "통하여",
        "위해",
        "위하여",
        "대한",
        "대해",
        "관한",
        "관해",
        "따라",
        "따른",
        "의해",
        "의하여",
        "하는",
        "되는",
        "있는",
        "없는",
    }
    return {w for w in words if w not in stop}


def _has_paraphrase_overlap(answer: str, reference: str) -> bool:
    """정답 구절의 핵심 어절(또는 앞 2글자 어근)이 답에 상당 부분 포함돼 있으면 단순 의역으로 본다."""
    ref_words = _content_words(reference)
    if not ref_words:
        return False
    ans_norm = _norm_chars(answer)
    hits = sum(1 for w in ref_words if w[:2] in ans_norm)
    return (hits / len(ref_words)) >= 0.5


def score_candidate(
    text: str,
    *,
    gold_sid: str,
    valid_sids: set[str],
    reference: str,
    question: str,
    gold_context: str,
    all_evidence_text: str,
    finish_reason: str = "stop",
) -> dict:
    """후보 답변 하나를 사실·근거·인용·말투 기준으로 점검한다."""
    ans = (text or "").strip()
    hard_issues: list[str] = []
    factual_issues: list[str] = []

    if not ans:
        hard_issues.append("empty")
    if finish_reason != "stop":
        hard_issues.append("truncated")
    if THINK_RE.search(ans):
        hard_issues.append("think_tag")
    if FOREIGN_RE.search(ans) and not FOREIGN_RE.search(all_evidence_text + question):
        hard_issues.append("foreign_script")
    if len(ans) < 10:
        hard_issues.append("too_short")
    if len(ans) > 320:
        hard_issues.append("too_long")

    formal = is_formal_style(ans)
    cits = extract_citations(ans)
    cit_set = set(cits)

    # 괄호 부가설명(예: '(제17799호, 2021.12.시행 예정)')을 뺀 핵심 정답 기준 재현율도 함께 계산
    recall = max(answer_recall(ans, reference), answer_recall(ans, _strip_parens(reference)))
    exact_hit = _norm_chars(reference) in _norm_chars(ans) if _norm_chars(reference) else False

    ans_nums = extract_numbers(ans)
    allowed_nums = extract_numbers(gold_context + " " + question)
    # 단순 개념 설명 숫자('0', '1' 단독)는 오탐 방지를 위해 제외
    ungrounded_nums = sorted(n for n in (ans_nums - allowed_nums) if n not in {"0", "1"})

    # 사실/근거 이슈 판별 (chosen vs rejected 구분 기준)
    if NOT_FOUND_RE.search(ans):
        factual_issues.append("false_not_found")
    if not exact_hit and recall < 0.70:
        # 의역(핵심 어근 50% 이상 포함)이면 'missing_answer_core'로 잡지 않는다.
        if recall < 0.25 and not _has_paraphrase_overlap(ans, reference):
            factual_issues.append("missing_answer_core")
        else:
            factual_issues.append("partial_answer")
    if not cits:
        factual_issues.append("missing_citation")
    else:
        invalid_cits = cit_set - valid_sids
        wrong_cits = (cit_set & valid_sids) - {gold_sid}
        if invalid_cits:
            factual_issues.append("invalid_citation")
        if wrong_cits:
            factual_issues.append("wrong_passage_citation")
        if gold_sid not in cit_set:
            factual_issues.append("gold_citation_missing")
    if ungrounded_nums:
        factual_issues.append("ungrounded_number")

    is_good_chosen = (
        not hard_issues
        and not formal
        and not factual_issues
        and (exact_hit or recall >= 0.70)
        and gold_sid in cit_set
    )

    # rejected는 반드시 '말투는 커뮤니티체이면서 사실/근거가 틀린 답'이어야 한다.
    severe_factual = {
        "false_not_found",
        "missing_answer_core",
        "wrong_passage_citation",
        "invalid_citation",
        "gold_citation_missing",
        "ungrounded_number",
    }
    has_clear_factual_error = bool(set(factual_issues) & severe_factual) or (
        "missing_citation" in factual_issues and "partial_answer" in factual_issues
    )
    is_valid_rejected = not hard_issues and not formal and has_clear_factual_error

    return {
        "text": ans,
        "len": len(ans),
        "formal": formal,
        "recall": round(recall, 4),
        "exact_hit": exact_hit,
        "citations": cits,
        "ungrounded_nums": ungrounded_nums,
        "hard_issues": hard_issues,
        "factual_issues": factual_issues,
        "is_good_chosen": is_good_chosen,
        "is_valid_rejected": is_valid_rejected,
    }


def _length_ratio(a: str, b: str) -> float:
    la, lb = max(len(a), 1), max(len(b), 1)
    return max(la, lb) / min(la, lb)


def build_pairs_from_candidates(
    input_rows: list[dict],
    candidate_rows: list[dict],
    *,
    tv2_gold_by_id: dict[str, str] | None = None,
    max_length_ratio: float = 2.5,
) -> tuple[list[dict], dict]:
    """문항별 후보 목록에서 고품질 on-policy DPO 선호쌍을 추출한다."""
    inputs_by_id = {r["id"]: r for r in input_rows}
    cands_by_id: dict[str, list[dict]] = {}
    for row in candidate_rows:
        qid = row["id"]
        cands_by_id[qid] = row["candidates"]

    pairs: list[dict] = []
    stats: Counter[str] = Counter()
    reject_reason_counts: Counter[str] = Counter()

    for qid, inp in inputs_by_id.items():
        if not inp.get("scored", True):
            stats["skipped_unscored"] += 1
            continue
        if qid not in cands_by_id:
            stats["missing_candidates"] += 1
            continue

        user_payload = json.loads(inp["messages"][1]["content"])
        evidence_list = user_payload["evidence"]
        valid_sids = {e["id"] for e in evidence_list}
        gold_sid = inp["gold_sid"]
        gold_ev = next(e for e in evidence_list if e["id"] == gold_sid)
        gold_context = gold_ev["title"] + " " + gold_ev["text"]
        all_ev_text = " ".join(e["title"] + " " + e["text"] for e in evidence_list)

        scored = [
            score_candidate(
                c["text"],
                gold_sid=gold_sid,
                valid_sids=valid_sids,
                reference=inp["answer_text"],
                question=inp["question"],
                gold_context=gold_context,
                all_evidence_text=all_ev_text,
                finish_reason=c.get("finish_reason") or "stop",
            )
            for c in cands_by_id[qid]
        ]

        chosen_pool = [s for s in scored if s["is_good_chosen"]]
        rejected_pool = [s for s in scored if s["is_valid_rejected"]]

        pair_source = "on_policy"
        chosen_item = None
        if chosen_pool:
            # 정확도(recall)가 가장 높고 간결한 후보를 chosen으로 선택
            chosen_pool.sort(key=lambda s: (-int(s["exact_hit"]), -s["recall"], s["len"]))
            chosen_item = chosen_pool[0]
        elif tv2_gold_by_id and qid in tv2_gold_by_id:
            # tone_tv2_train.jsonl은 별도 방해 지문 셔플을 썼으므로 인용 번호를 현재 입력의 gold_sid로 맞춘다.
            gold_ans = CIT_RE.sub(f"[{gold_sid}]", tv2_gold_by_id[qid].strip())
            g_score = score_candidate(
                gold_ans,
                gold_sid=gold_sid,
                valid_sids=valid_sids,
                reference=inp["answer_text"],
                question=inp["question"],
                gold_context=gold_context,
                all_evidence_text=all_ev_text,
            )
            if g_score["is_good_chosen"]:
                chosen_item = g_score
                pair_source = "tv2_gold_fallback"

        if chosen_item is None:
            stats["no_valid_chosen"] += 1
            continue
        if not rejected_pool:
            stats["no_valid_rejected"] += 1
            continue

        # chosen과 길이가 가장 비슷하면서 사실/근거 오류가 분명한 rejected 선택 (길이 편향 방지)
        rejected_pool.sort(
            key=lambda s: (
                _length_ratio(chosen_item["text"], s["text"]) > max_length_ratio,
                -len(s["factual_issues"]),
                abs(s["len"] - chosen_item["len"]),
            )
        )
        rejected_item = rejected_pool[0]
        if chosen_item["text"] == rejected_item["text"]:
            stats["identical_skip"] += 1
            continue
        if _length_ratio(chosen_item["text"], rejected_item["text"]) > max_length_ratio:
            stats["length_ratio_skip"] += 1
            continue

        for reason in rejected_item["factual_issues"]:
            reject_reason_counts[reason] += 1
        stats[f"paired_{pair_source}"] += 1

        pairs.append(
            {
                "id": qid,
                "doc_id": inp["doc_id"],
                "persona": inp["persona"],
                "gold_sid": gold_sid,
                "source": pair_source,
                "question": inp["question"],
                "reference": inp["answer_text"],
                "prompt": inp["messages"],
                "chosen": [{"role": "assistant", "content": chosen_item["text"]}],
                "rejected": [{"role": "assistant", "content": rejected_item["text"]}],
                "chosen_recall": chosen_item["recall"],
                "rejected_recall": rejected_item["recall"],
                "rejected_reasons": rejected_item["factual_issues"],
                "length_ratio": round(_length_ratio(chosen_item["text"], rejected_item["text"]), 2),
            }
        )

    summary = {
        "total_inputs": len(inputs_by_id),
        "total_pairs": len(pairs),
        "stats": dict(sorted(stats.items())),
        "reject_reason_counts": dict(reject_reason_counts.most_common()),
        "mean_chosen_len": round(sum(len(p["chosen"][0]["content"]) for p in pairs) / len(pairs), 1)
        if pairs
        else 0.0,
        "mean_rejected_len": round(sum(len(p["rejected"][0]["content"]) for p in pairs) / len(pairs), 1)
        if pairs
        else 0.0,
    }
    return pairs, summary


def write_review_csv(path: Path, pairs: list[dict], limit: int = 30) -> None:
    """사람 검수용 표본 CSV를 저장한다(결정적 해시 순서)."""
    ordered = sorted(
        pairs,
        key=lambda p: hashlib.sha256(("dpo-review-v1:" + p["id"]).encode("utf-8")).hexdigest(),
    )
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "id",
                "persona",
                "source",
                "gold_sid",
                "question",
                "reference",
                "chosen",
                "rejected",
                "rejected_reasons",
                "길이비율",
                "사람판정(O/X)",
                "메모",
            ]
        )
        for p in ordered[:limit]:
            w.writerow(
                [
                    p["id"],
                    p["persona"],
                    p["source"],
                    p["gold_sid"],
                    p["question"],
                    p["reference"],
                    p["chosen"][0]["content"],
                    p["rejected"][0]["content"],
                    ",".join(p["rejected_reasons"]),
                    p["length_ratio"],
                    "",
                    "",
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter tv2 candidates into DPO preference pairs")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/dpo-tv2/pairs"))
    parser.add_argument("--tv2-train", type=Path, default=None, help="선택: tone_tv2_train.jsonl(fallback chosen용)")
    parser.add_argument("--max-length-ratio", type=float, default=2.5)
    args = parser.parse_args()

    input_rows = read_rows(args.inputs)
    cand_rows: list[dict] = []
    for p in args.candidates:
        cand_rows.extend(read_rows(p))

    tv2_gold_by_id: dict[str, str] | None = None
    if args.tv2_train and args.tv2_train.exists():
        tv2_gold_by_id = {}
        for r in read_rows(args.tv2_train):
            qid = r.get("id")
            msgs = r.get("messages") or []
            if qid and msgs and msgs[-1].get("role") == "assistant":
                tv2_gold_by_id[qid] = msgs[-1]["content"]

    pairs, summary = build_pairs_from_candidates(
        input_rows,
        cand_rows,
        tv2_gold_by_id=tv2_gold_by_id,
        max_length_ratio=args.max_length_ratio,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = args.out_dir / "dpo_pairs.jsonl"
    write_jsonl(pairs_path, pairs)
    write_review_csv(args.out_dir / "review_dpo_pairs.csv", pairs)
    summary["pairs_path"] = str(pairs_path)
    summary["pairs_sha256"] = sha256(pairs_path)
    (args.out_dir / "pairs_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
