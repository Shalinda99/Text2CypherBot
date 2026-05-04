"""
finetune.py
-----------
LoRA fine-tunes a small open base model on the text2cypher chat-format
dataset produced by `prepare_data.py`.

Usage (local):
    python src/finetune.py \
        --base_model Qwen/Qwen2.5-1.5B-Instruct \
        --data_path data/text2cypher_train.jsonl \
        --output_dir checkpoints/text2cypher-lora \
        --max_steps 1500

Usage (Modal, serverless GPU):
    modal run src/finetune.py

Notes:
- Default base is Qwen2.5-1.5B-Instruct: it has a strong code prior
  (good for SQL/Cypher) and fits a single mid-range GPU comfortably.
- For higher quality, swap in `Qwen/Qwen2.5-Coder-7B-Instruct` or
  `meta-llama/Llama-3.1-8B-Instruct` if you have the hardware.
- Unlike Dopplebot's 100-step style-transfer run, Cypher generation is
  a *capability* task — give it more steps (1000-3000) and more data.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


# ---------------------------------------------------------------------------
# Core training routine (used by both local CLI and Modal entrypoint)
# ---------------------------------------------------------------------------
def run_training(
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    data_path: str = "data/text2cypher_train.jsonl",
    output_dir: str = "checkpoints/text2cypher-lora",
    max_steps: int = 1500,
    learning_rate: float = 2e-4,
    per_device_batch_size: int = 2,
    grad_accum_steps: int = 8,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    max_seq_length: int = 2048,
    gradient_checkpointing: bool = True,
    seed: int = 42,
) -> str:
    import inspect

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        TrainingArguments,
    )
    from trl import SFTTrainer
    try:
        from trl import SFTConfig  # type: ignore
    except ImportError:
        SFTConfig = None  # type: ignore

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        print(
            "\n[finetune] WARNING: no CUDA GPU detected. Training a 1.5B "
            "model on CPU will take days per 1500 steps. Either:\n"
            "  - run on Modal:  modal run src/finetune.py\n"
            "  - run on a Colab/Kaggle T4/L4 notebook, or\n"
            "  - use --cpu_smoke for a tiny pipeline-validation run only.\n"
        )

    # ---- tokenizer / model ----
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.config.use_cache = False

    # ---- LoRA ----
    # We target both attention and MLP projections because Cypher
    # generation requires more representational change than pure
    # style transfer (compare with Dopplebot, which only adapts q/k/v/o).
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # ---- dataset ----
    raw = load_dataset("json", data_files=data_path, split="train")

    def format_example(ex):
        text = tokenizer.apply_chat_template(
            ex["messages"], tokenize=False, add_generation_prompt=False
        )
        return {"text": text}

    ds = raw.map(format_example, remove_columns=raw.column_names)

    # ---- training ----
    common_args = dict(
        output_dir=output_dir,
        per_device_train_batch_size=per_device_batch_size,
        gradient_accumulation_steps=grad_accum_steps,
        learning_rate=learning_rate,
        max_steps=max_steps,
        logging_steps=20,
        save_strategy="steps",
        save_steps=max(200, max_steps // 5),
        save_total_limit=2,
        bf16=torch.cuda.is_available(),
        report_to="none",
        seed=seed,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        gradient_checkpointing=gradient_checkpointing,
    )

    sft_init_params = set(inspect.signature(SFTTrainer.__init__).parameters)

    if SFTConfig is not None:
        sft_cfg_params = set(inspect.signature(SFTConfig.__init__).parameters)
        cfg_kwargs = dict(common_args)
        if "dataset_text_field" in sft_cfg_params:
            cfg_kwargs["dataset_text_field"] = "text"
        if "max_seq_length" in sft_cfg_params:
            cfg_kwargs["max_seq_length"] = max_seq_length
        if "packing" in sft_cfg_params:
            cfg_kwargs["packing"] = False
        args = SFTConfig(**cfg_kwargs)
        trainer_kwargs = dict(model=model, train_dataset=ds, args=args)
    else:
        args = TrainingArguments(**common_args)
        trainer_kwargs = dict(
            model=model,
            train_dataset=ds,
            args=args,
            dataset_text_field="text",
            max_seq_length=max_seq_length,
            packing=False,
        )

    if "processing_class" in sft_init_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in sft_init_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer_kwargs = {k: v for k, v in trainer_kwargs.items() if k in sft_init_params}

    trainer = SFTTrainer(**trainer_kwargs)
    trainer.train()

    # ---- save adapter only ----
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    meta = {
        "base_model": base_model,
        "max_steps": max_steps,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "max_seq_length": max_seq_length,
    }
    with open(os.path.join(output_dir, "text2cypher_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nLoRA adapter saved to: {output_dir}")
    return output_dir


# ---------------------------------------------------------------------------
# Local CLI
# ---------------------------------------------------------------------------
def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--data_path", default="data/text2cypher_train.jsonl")
    p.add_argument("--output_dir", default="checkpoints/text2cypher-lora")
    p.add_argument("--max_steps", type=int, default=1500)
    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--per_device_batch_size", type=int, default=2)
    p.add_argument("--grad_accum_steps", type=int, default=8)
    p.add_argument("--max_seq_length", type=int, default=2048)
    p.add_argument(
        "--cpu_smoke",
        action="store_true",
        help=(
            "Tiny pipeline-validation run for CPU: swaps in a 1.1B base, "
            "20 steps, batch 1, seq len 512. NOT for real training."
        ),
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Modal serverless entrypoint
# ---------------------------------------------------------------------------
try:
    import modal  # type: ignore

    _image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch>=2.4.0",
            "transformers>=4.44.0",
            "peft>=0.12.0",
            "datasets>=2.18.0",
            "accelerate>=0.30.0",
            "trl>=0.12.0",
            "sentencepiece>=0.2.0",
            "huggingface-hub>=0.24.0",
        )
        # Ship prepare_data.py into the container so train_modal can build
        # the dataset on the remote machine.
        .add_local_file("src/prepare_data.py", "/root/prepare_data.py")
    )

    _app = modal.App("text2cypher-finetune", image=_image)
    _volume = modal.Volume.from_name(
        "text2cypher-checkpoints", create_if_missing=True
    )

    def _do_train(
        base_model: str,
        max_steps: int,
        max_examples: int | None,
        output_subdir: str,
        per_device_batch_size: int,
        grad_accum_steps: int,
        max_seq_length: int,
        gradient_checkpointing: bool,
    ):
        # Build the dataset inside the Modal container so we don't have to
        # ship a >100 MB JSONL through Modal's `add_local_file`.
        from prepare_data import build_dataset  # type: ignore

        data_path = "/tmp/text2cypher_train.jsonl"
        build_dataset(output_path=data_path, max_examples=max_examples)

        out_dir = f"/ckpt/{output_subdir}"
        run_training(
            base_model=base_model,
            data_path=data_path,
            output_dir=out_dir,
            max_steps=max_steps,
            per_device_batch_size=per_device_batch_size,
            grad_accum_steps=grad_accum_steps,
            max_seq_length=max_seq_length,
            gradient_checkpointing=gradient_checkpointing,
        )
        _volume.commit()
        print(f"\n[modal] Adapter committed to 'text2cypher-checkpoints' at /{output_subdir}")
        print(
            "[modal] Download to your laptop with:\n"
            f"        modal volume get text2cypher-checkpoints {output_subdir} ./checkpoints/"
        )

    # --- default (L4, ~45 min) -------------------------------------------------
    @_app.function(
        gpu="L4",
        timeout=60 * 60 * 4,
        volumes={"/ckpt": _volume},
        # If the dataset / base model is gated, create a Modal secret named
        # "huggingface-secret" with HF_TOKEN=... and uncomment the line below:
        # secrets=[modal.Secret.from_name("huggingface-secret")],
    )
    def train_modal(
        base_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
        max_steps: int = 1500,
        max_examples: int | None = 20000,
        output_subdir: str = "text2cypher-lora-qwen-1_5b",
    ):
        _do_train(
            base_model=base_model,
            max_steps=max_steps,
            max_examples=max_examples,
            output_subdir=output_subdir,
            per_device_batch_size=2,
            grad_accum_steps=8,
            max_seq_length=2048,
            gradient_checkpointing=True,
        )

    # --- fast (A100-40GB, ~12-15 min) -----------------------------------------
    @_app.function(
        gpu="A100-40GB",
        timeout=60 * 60 * 2,
        volumes={"/ckpt": _volume},
        # secrets=[modal.Secret.from_name("huggingface-secret")],
    )
    def train_modal_fast(
        base_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
        max_steps: int = 600,
        max_examples: int | None = 15000,
        output_subdir: str = "text2cypher-lora-qwen-1_5b-fast",
    ):
        _do_train(
            base_model=base_model,
            max_steps=max_steps,
            max_examples=max_examples,
            output_subdir=output_subdir,
            # batch 4 × accum 4 = effective 16 (same as before).
            # batch 8 OOMs at the fp32 logits upcast: Qwen2.5 vocab is 152k,
            # so logits alone are 8*1024*152000*4 ≈ 4.6 GB. batch 4 halves
            # that and leaves comfortable headroom on a 40 GB A100.
            per_device_batch_size=4,
            grad_accum_steps=4,
            max_seq_length=1024,
            gradient_checkpointing=False,
        )

    @_app.local_entrypoint()
    def main(
        preset: str = "default",   # "default" (L4) | "fast" (A100-40GB)
        base_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
        max_steps: int | None = None,
        max_examples: int | None = None,
        output_subdir: str | None = None,
    ):
        """Local entrypoint. Pick a preset and Modal does the rest."""
        if preset == "fast":
            train_modal_fast.remote(
                base_model=base_model,
                max_steps=max_steps if max_steps is not None else 600,
                max_examples=max_examples if max_examples is not None else 15000,
                output_subdir=output_subdir or "text2cypher-lora-qwen-1_5b-fast",
            )
        elif preset == "default":
            train_modal.remote(
                base_model=base_model,
                max_steps=max_steps if max_steps is not None else 1500,
                max_examples=max_examples if max_examples is not None else 20000,
                output_subdir=output_subdir or "text2cypher-lora-qwen-1_5b",
            )
        else:
            raise SystemExit(f"unknown preset: {preset!r} (use 'default' or 'fast')")

except ImportError:
    pass


if __name__ == "__main__":
    args = _parse_args()
    if args.cpu_smoke:
        run_training(
            base_model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            data_path=args.data_path,
            output_dir=args.output_dir,
            max_steps=20,
            learning_rate=2e-4,
            per_device_batch_size=1,
            grad_accum_steps=4,
            max_seq_length=512,
        )
    else:
        run_training(
            base_model=args.base_model,
            data_path=args.data_path,
            output_dir=args.output_dir,
            max_steps=args.max_steps,
            learning_rate=args.learning_rate,
            per_device_batch_size=args.per_device_batch_size,
            grad_accum_steps=args.grad_accum_steps,
            max_seq_length=args.max_seq_length,
        )
