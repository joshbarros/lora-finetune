"""LoRA fine-tuning entrypoint. Run on a GPU (Kaggle / Colab / VPS with GPU).

    pip install transformers peft trl datasets accelerate
    python -m app.prep                       # writes train.jsonl / eval.jsonl from data/sample.jsonl
    python -m app.train --data train.jsonl --base Qwen/Qwen2.5-0.5B --out lora-out

CI does NOT run this file — training needs compute. CI tests app.prep and app.eval instead.
"""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="LoRA SFT")
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--data", default="train.jsonl")
    ap.add_argument("--out", default="lora-out")
    ap.add_argument("--epochs", type=int, default=1)
    return ap


def main() -> int:
    args = build_parser().parse_args()
    try:
        from datasets import load_dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTTrainer
    except ImportError:
        print("Training deps missing. Install:")
        print("  pip install transformers peft trl datasets accelerate")
        print(
            f"Then run: python -m app.train --data {args.data} --base {args.base} --out {args.out}"
        )
        return 0

    ds = load_dataset("json", data_files=args.data, split="train")
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base)
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    )
    trainer = SFTTrainer(
        model=model,
        tokenizer=tok,
        train_dataset=ds,
        peft_config=lora,
        args=__import__("transformers").TrainingArguments(
            output_dir=args.out,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=1,
            logging_steps=1,
        ),
    )
    trainer.train()
    trainer.save_model(args.out)
    print("saved adapter to", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
