"""Colab GPU entry point. Model and tokenizer are fetched from the pinned revision."""
import argparse
from pathlib import Path

import yaml

from scripts.freeze_splits import DATA, read_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True, help="Persistent Colab Drive directory")
    run_dir = parser.parse_args().run_dir
    if (run_dir / "adapter").exists():
        raise FileExistsError(run_dir / "adapter")
    from unsloth import FastLanguageModel
    import torch
    from transformers import Trainer, TrainingArguments, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA Colab runtime is required.")
    set_seed(42)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/Qwen3-14B-unsloth-bnb-4bit",
        revision="46105e245750aad3be7fd1d81c21cb03a0e438ed",
        max_seq_length=2048, load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model, r=16, lora_alpha=32, lora_dropout=0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=42,
    )
    expected = [r["id"] for r in read_rows(Path("research/training/first-sft-ids.jsonl"))]
    allowed = {r["question_id"] for r in read_rows(Path("data/splits/train.jsonl"))}
    if not set(expected) <= allowed or len(set(expected)) != 128:
        raise ValueError("Invalid first-SFT manifest")
    corpus = {r["context_id"]: r for r in read_rows(DATA / "corpus.jsonl")}
    questions = {r["id"]: r for r in read_rows(DATA / "train_candidates.jsonl")}
    prompt = yaml.safe_load(Path("prompts/qa.yaml").read_text())
    examples = []
    for qid in expected:
        row = questions[qid]
        doc = corpus[row["context_id"]]
        context = f"[{doc['doc_title']}]\n{doc['context']}"
        messages = [{"role": "system", "content": prompt["system"]},
                    {"role": "user", "content": prompt["user"].format(question=row["question"], context=context)},
                    {"role": "assistant", "content": row["answer_text"]}]
        prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        ids = tokenizer.encode(full, add_special_tokens=False)
        pre = tokenizer.encode(prefix, add_special_tokens=False)
        if len(ids) > 2048 or ids[:len(pre)] != pre or len(ids) == len(pre):
            raise ValueError(f"Invalid assistant span for {row['id']}")
        examples.append({"input_ids": ids, "attention_mask": [1] * len(ids),
                         "labels": [-100] * len(pre) + ids[len(pre):]})
    output = run_dir / "adapter"
    args = TrainingArguments(output_dir=str(run_dir / "checkpoints"), num_train_epochs=1,
                             per_device_train_batch_size=1, gradient_accumulation_steps=4,
                             learning_rate=1e-4, logging_steps=1, save_strategy="steps", save_steps=8, save_total_limit=2,
                             bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(),
                             report_to="none", seed=42)
    trainer = Trainer(model=model, args=args, train_dataset=examples)
    from transformers.trainer_utils import get_last_checkpoint
    checkpoints = run_dir / "checkpoints"
    previous = get_last_checkpoint(str(checkpoints)) if checkpoints.is_dir() else None
    result = trainer.train(resume_from_checkpoint=previous)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    trainer.save_metrics("train", result.metrics)


if __name__ == "__main__":
    main()
