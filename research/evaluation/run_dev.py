"""Development BM25 and gold-context inputs. Run from the repository root."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import mean

import numpy as np
import yaml
from jinja2.sandbox import ImmutableSandboxedEnvironment
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer

from research.evaluation.questions import evaluation_questions
from scripts.freeze_splits import DATA, read_rows

OUT = Path("outputs/dev-baseline")
FINAL_OUT = Path("outputs/final-evaluation")
TERM = re.compile(r"[가-힣]+|[a-z]+|\d+", re.I)


def terms(text):
    result = []
    for word in TERM.findall(text.lower()):
        result.append(word)
        if "가" <= word[0] <= "힣":
            result.extend(word[i:i+2] for i in range(len(word)-1))
    return result


def chunks(text, tokenizer):
    start = 0
    while start < len(text):
        offsets = tokenizer.encode(text[start:], add_special_tokens=False).offsets
        if not offsets:
            break
        end = start + offsets[min(256, len(offsets)) - 1][1]
        while len(tokenizer.encode(text[start:end], add_special_tokens=False).ids) > 256:
            end -= 1
        if end <= start:
            raise ValueError("Invalid token offset")
        yield text[start:end]
        start = end


def input_budget(split):
    config = yaml.safe_load(Path("config/generation.yaml").read_text())
    section = {"dev": "context", "final": "final_context"}[split]
    return config[section]["max_input_tokens"]


class Inputs:
    def __init__(self, split="dev"):
        directory = Path("outputs/qwen-tokenizer")
        for file, expected in {
            "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
            "tokenizer_config.json": "5f95699c6cf42ee1e3ea6c468d6a1ad61fef4aadf5802b1b56fddbf68370a192",
        }.items():
            if hashlib.sha256((directory / file).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected {file}")
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        template = json.loads((directory / "tokenizer_config.json").read_text())["chat_template"]
        self.chat = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(template)
        self.prompt = yaml.safe_load(Path("prompts/qa.yaml").read_text())
        self.cap = input_budget(split)

    def messages(self, question, context):
        return [{"role": "system", "content": self.prompt["system"]},
                {"role": "user", "content": self.prompt["user"].format(question=question, context=context)}]

    def length(self, messages):
        rendered = self.chat.render(messages=messages, add_generation_prompt=True, enable_thinking=False)
        return len(self.tokenizer.encode(rendered, add_special_tokens=False).ids)

    def pack(self, question, hits):
        context, kept = "", []
        for cid, title, text in hits:
            prefix = context + ("\n\n" if context else "") + f"[{title}]\n"
            n = self.length(self.messages(question, prefix + text))
            if n <= self.cap:
                context = prefix + text
                kept.append(cid)
                continue
            lo, hi = 0, len(text)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self.length(self.messages(question, prefix + text[:mid])) <= self.cap:
                    lo = mid
                else:
                    hi = mid - 1
            if text[:lo].strip():
                context = prefix + text[:lo]
                kept.append(cid)
            break
        messages = self.messages(question, context)
        assert self.length(messages) <= self.cap
        return messages, kept


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "final"), default="dev")
    split = parser.parse_args().split
    out = OUT if split == "dev" else FINAL_OUT
    inputs = Inputs(split)
    docs = read_rows(DATA / "corpus.jsonl")
    by_id = {d["context_id"]: d for d in docs}
    index_rows = [(d["context_id"], d["doc_title"], t)
                  for d in docs for t in chunks(d["context"], inputs.tokenizer) if t.strip()]
    index = BM25Okapi([terms(title + " " + text) for _, title, text in index_rows])
    gold_inputs, search_inputs, scores = [], [], []
    for q in evaluation_questions(split):
        cid = q["context_id"]
        scores_by_chunk = index.get_scores(terms(q["question"]))
        positive = np.flatnonzero(scores_by_chunk > 0)
        top20 = positive[np.argsort(-scores_by_chunk[positive], kind="stable")[:20]]
        hits = [index_rows[i] for i in top20[:5]]
        messages, kept = inputs.pack(q["question"], hits)
        search_inputs.append({"id": q["id"], "messages": messages})
        if split == "final":
            continue
        doc = by_id[cid]
        gold, _ = inputs.pack(q["question"], [(cid, doc["doc_title"], doc["context"])])
        gold_inputs.append({"id": q["id"], "messages": gold})
        ranked = [hit[0] for hit in hits]
        scores.append({"id": q["id"], "hit_at_5": cid in ranked, "input_hit": cid in kept,
                       "input_tokens": inputs.length(messages), "ranked_contexts": ranked, "packed_contexts": kept})
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "retrieved.jsonl", search_inputs)
    if split == "final":
        return
    write_rows(out / "gold.jsonl", gold_inputs)
    write_rows(OUT / "per_query.jsonl", scores)
    result = {"dev": len(scores), "contexts": len(docs), "chunks": len(index_rows),
              "hit_at_5_count": sum(r["hit_at_5"] for r in scores),
              "input_hit_count": sum(r["input_hit"] for r in scores),
              "mean_input_tokens": round(mean(r["input_tokens"] for r in scores), 1),
              "max_input_tokens": max(r["input_tokens"] for r in scores)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
