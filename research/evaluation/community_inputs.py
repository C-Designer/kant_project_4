"""3인 SFT 비교용 평가 입력: QA 문항을 서비스 답글 형식(community.yaml v5 + 페르소나)으로 바꾼다.

저장소 루트에서 실행한다.
    python -m research.evaluation.community_inputs --split dev
    python -m research.evaluation.community_inputs --split final

정답 지문만 넣은 시험지를 outputs/community-eval/<split>-gold.jsonl에 쓴다. 다른 지문을 더 넣는
방법은 messages()에 지문 목록을 직접 넘긴다. 입력이 한도를 넘으면 자르지 않고 멈춘다.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import yaml

from research.evaluation.questions import evaluation_questions
from research.evaluation.run_dev import Inputs
from scripts.freeze_splits import DATA, read_rows

PROMPT = Path("prompts/community.yaml")
PROMPT_SHA256 = "367d451d138b46f381adc6c92cbfaba9cb4d729bb4d71649768e951eeea309f1"  # version 5, 743f1e2
SALT = "persona-v1:"
UNSCORED = ("dry_joker", "claim_checker")  # 일부러 틀리게 만든 페르소나: 정확성·입력 근거를 채점하지 않는다
MAX_INPUT_TOKENS = 3584
ASSIGNMENTS = {"dev": Path("research/evaluation/dev/community-personas.jsonl"),
               "final": Path("research/evaluation/final/community-personas.jsonl")}
OUT = Path("outputs/community-eval")


def load_prompt(path=PROMPT):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROMPT_SHA256:
        raise ValueError(f"{path} is not community.yaml version 5 (git show 743f1e2:prompts/community.yaml)")
    return yaml.safe_load(raw.decode("utf-8"))


def assign(ids, roles):
    """Sort by salted hash, then deal personas in prompt order so counts differ by at most one."""
    order = sorted(ids, key=lambda i: hashlib.sha256((SALT + i).encode("utf-8")).hexdigest())
    persona = {i: roles[k % len(roles)] for k, i in enumerate(order)}
    return [{"question_id": i, "persona": persona[i], "scored": persona[i] not in UNSCORED} for i in ids]


def messages(prompt, role, question, passages):
    """Same assembly as the service's ReplyModel.pack, without trimming. passages: [(title, text)]."""
    persona = prompt["personas"][role]
    system = "\n".join((prompt["system"], "가상 정치 성향: " + persona["orientation"], persona["instruction"],
                        "말투 예시(현재 대화와 무관): " + persona["example"], prompt["output_check"]))
    data = dict(post=question, target=question, parent=None, recent=[],
                evidence=[dict(id=f"S{n}", title=title, text=text) for n, (title, text) in enumerate(passages, 1)])
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]


def write_jsonl(path, rows):
    # LF and UTF-8 on every OS so the sha256 matches between Windows and Colab.
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "final"), default="dev")
    parser.add_argument("--prompt", default=PROMPT, help="saved copy of community.yaml v5")
    args = parser.parse_args()
    prompt = load_prompt(args.prompt)
    questions = evaluation_questions(args.split)
    rows = assign([q["id"] for q in questions], list(prompt["personas"]))
    if rows != read_rows(ASSIGNMENTS[args.split]):
        raise ValueError(f"Persona assignment differs from {ASSIGNMENTS[args.split]}")
    corpus = {d["context_id"]: d for d in read_rows(DATA / "corpus.jsonl")}
    inputs = Inputs()
    sheet = []
    for q, row in zip(questions, rows):
        doc = corpus[q["context_id"]]
        m = messages(prompt, row["persona"], q["question"], [(doc["doc_title"], doc["context"])])
        n = inputs.length(m)
        if n > MAX_INPUT_TOKENS:
            raise ValueError(f"{q['id']}: input {n} tokens exceeds {MAX_INPUT_TOKENS}")
        sheet.append({"id": q["id"], "persona": row["persona"], "scored": row["scored"],
                      "input_tokens": n, "messages": m})
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.split}-gold.jsonl"
    write_jsonl(path, sheet)
    tokens = [r["input_tokens"] for r in sheet]
    print(json.dumps({
        "split": args.split, "questions": len(sheet), "scored": sum(r["scored"] for r in sheet),
        "personas": dict(Counter(r["persona"] for r in sheet)),
        "mean_input_tokens": round(sum(tokens) / len(tokens), 1), "max_input_tokens": max(tokens),
        "sheet": str(path), "sheet_sha256": sha256(path),
        "assignment_sha256": sha256(ASSIGNMENTS[args.split]), "prompt_sha256": PROMPT_SHA256,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
