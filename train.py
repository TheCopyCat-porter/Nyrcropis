"""
LoRA fine-tune a base model on the middle-school essay dataset.

Usage:
    # 7B primary run
    python train.py --base_model unsloth/Qwen2.5-7B-Instruct --output_dir outputs/fake-essay-7b

    # 3B secondary run
    python train.py --base_model unsloth/Qwen2.5-3B-Instruct --output_dir outputs/fake-essay-3b

Assumes data/train.jsonl + data/eval.jsonl already exist (run prep_data.py first).
Designed for a single GPU with >=16GB VRAM (24GB+ recommended for 7B).
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import TrainingArguments
from trl import SFTTrainer
from unsloth import FastLanguageModel, is_bfloat16_supported


def load_jsonl(path: str) -> Dataset:
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return Dataset.from_list(rows)


def format_example(example, tokenizer):
    """Render a single chat example through the model's chat template."""
    text = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--train_path", default="data/train.jsonl")
    ap.add_argument("--eval_path", default="data/eval.jsonl")
    ap.add_argument("--max_seq_len", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lora_rank", type=int, default=32)
    ap.add_argument("--load_in_4bit", action="store_true", default=True)
    args = ap.parse_args()

    print(f"[cuda] available={torch.cuda.is_available()} "
          f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

    print(f"[model] loading {args.base_model}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_len,
        dtype=None,  # auto: bf16 if supported else fp16
        load_in_4bit=args.load_in_4bit,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=args.lora_rank,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=1337,
    )

    train_ds = load_jsonl(args.train_path)
    eval_ds = load_jsonl(args.eval_path)
    print(f"[data] train={len(train_ds)} eval={len(eval_ds)}")

    train_ds = train_ds.map(lambda ex: format_example(ex, tokenizer))
    eval_ds = eval_ds.map(lambda ex: format_example(ex, tokenizer))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        bf16=is_bfloat16_supported(),
        fp16=not is_bfloat16_supported(),
        optim="adamw_8bit",
        weight_decay=0.01,
        seed=1337,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        dataset_text_field="text",
        max_seq_length=args.max_seq_len,
        args=training_args,
        packing=False,
    )

    trainer.train()

    # Save the LoRA adapter only (small, fast to ship around).
    adapter_dir = output_dir / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"[done] LoRA adapter saved to {adapter_dir}")
    print("Next: run export_mlx.sh (7B) or export_gguf.sh (3B) to package for inference.")


if __name__ == "__main__":
    main()
