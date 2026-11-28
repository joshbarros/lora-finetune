# LoRA finetune

A LoRA fine-tuning **recipe**: data prep, a real training script, and an eval.

![license](https://img.shields.io/badge/license-MIT-blue)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![CI](https://github.com/joshbarros/lora-finetune/actions/workflows/ci.yml/badge.svg)

## Why

Fine-tuning is only worth it with a clean dataset, a small adapter, and an eval — otherwise you're
guessing. This repo makes the boring parts explicit and keeps the training honest.

## Pipeline

1. **Prep** (`app/prep.py`) — turn `{instruction, output}` rows into chat-format training data.
2. **Train** (`app/train.py`) — LoRA SFT with `peft` + `trl` (r=16, target `q_proj`/`v_proj`). Needs a GPU.
3. **Eval** (`app/eval.py`) — keyword recall + pass rate on held-out outputs, so you can compare base vs adapter.

## Run

```bash
python -m app.prep                                    # data/sample.jsonl → train/eval split
pip install transformers peft trl datasets accelerate  # on a GPU machine
python -m app.train --data train.jsonl --base Qwen/Qwen2.5-0.5B --out lora-out
```

> CI tests **prep + eval** (offline). Training runs where there's a GPU — Kaggle, Colab, or a GPU VPS.
