"""
inference.py
------------
Loads the base model + LoRA adapter and exposes a single `generate_cypher()`
function used by the CLI in `app.py`.

Tries vLLM first (fast batched inference). Falls back to plain
transformers + PEFT if vLLM isn't installed or no GPU is available.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional


SYSTEM_PROMPT = (
    "You are an expert Neo4j Cypher query generator. "
    "Given a graph database schema and a natural-language question, "
    "output ONLY a single valid Cypher query that answers the question. "
    "Do not include explanations, markdown fences, or any text other "
    "than the Cypher query itself. Use the labels, relationship types, "
    "and properties exactly as they appear in the provided schema."
)

DEFAULT_BASE_MODEL = os.environ.get(
    "TEXT2CYPHER_BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"
)
DEFAULT_ADAPTER_DIR = os.environ.get(
    "TEXT2CYPHER_ADAPTER_DIR", "checkpoints/text2cypher-lora"
)


@dataclass
class GenConfig:
    # Cypher generation should be near-deterministic — we want correctness,
    # not creativity. Lower temperature + top_p than Dopplebot.
    temperature: float = 0.1
    top_p: float = 0.95
    max_new_tokens: int = 384
    repetition_penalty: float = 1.05


def _build_user_message(question: str, schema: Optional[str]) -> str:
    question = question.strip()
    schema = (schema or "").strip()
    if schema:
        return f"Schema:\n{schema}\n\nQuestion:\n{question}"
    return f"Question:\n{question}"


def _strip_cypher(text: str) -> str:
    """Remove markdown fences the model may emit despite the system prompt."""
    text = text.strip()
    fence = re.match(r"^```(?:cypher)?\s*(.*?)\s*```\s*$", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    return text


# ---------------------------------------------------------------------------
# Backend: transformers + PEFT (always available)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _load_hf_backend(base_model: str, adapter_dir: Optional[str]):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    if adapter_dir and os.path.isdir(adapter_dir):
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir)
        print(f"[inference] Loaded LoRA adapter from {adapter_dir}")
    else:
        print(
            "[inference] No adapter found — running base model only. "
            "Train one with: python src/finetune.py"
        )

    model.eval()
    return tokenizer, model


def _generate_hf(
    question: str,
    schema: Optional[str],
    base_model: str,
    adapter_dir: Optional[str],
    cfg: GenConfig,
    stream: bool = False,
) -> str:
    import torch
    from transformers import TextStreamer

    tokenizer, model = _load_hf_backend(base_model, adapter_dir)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_message(question, schema)},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    streamer = (
        TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        if stream else None
    )

    do_sample = cfg.temperature > 0.0
    with torch.no_grad():
        out = model.generate(
            **inputs,
            do_sample=do_sample,
            temperature=cfg.temperature if do_sample else 1.0,
            top_p=cfg.top_p if do_sample else 1.0,
            max_new_tokens=cfg.max_new_tokens,
            max_length=None,
            repetition_penalty=cfg.repetition_penalty,
            pad_token_id=tokenizer.pad_token_id,
            streamer=streamer,
        )
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    raw = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return _strip_cypher(raw)


# ---------------------------------------------------------------------------
# Backend: vLLM (optional, faster)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _load_vllm_backend(base_model: str, adapter_dir: Optional[str]):
    from vllm import LLM  # type: ignore
    from vllm.lora.request import LoRARequest  # type: ignore
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    enable_lora = bool(adapter_dir and os.path.isdir(adapter_dir))
    llm = LLM(
        model=base_model,
        enable_lora=enable_lora,
        max_lora_rank=32,
        dtype="bfloat16",
    )
    lora_req = (
        LoRARequest("text2cypher", 1, adapter_dir) if enable_lora else None
    )
    return tokenizer, llm, lora_req


def _generate_vllm(
    question: str,
    schema: Optional[str],
    base_model: str,
    adapter_dir: Optional[str],
    cfg: GenConfig,
) -> str:
    from vllm import SamplingParams  # type: ignore

    tokenizer, llm, lora_req = _load_vllm_backend(base_model, adapter_dir)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_message(question, schema)},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    sp = SamplingParams(
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        max_tokens=cfg.max_new_tokens,
        repetition_penalty=cfg.repetition_penalty,
    )
    outputs = llm.generate([prompt], sp, lora_request=lora_req)
    return _strip_cypher(outputs[0].outputs[0].text.strip())


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def generate_cypher(
    question: str,
    schema: Optional[str] = None,
    base_model: str = DEFAULT_BASE_MODEL,
    adapter_dir: Optional[str] = DEFAULT_ADAPTER_DIR,
    cfg: Optional[GenConfig] = None,
    backend: str = "auto",  # "auto" | "vllm" | "hf"
    stream: bool = False,
) -> str:
    cfg = cfg or GenConfig()

    if backend == "auto":
        try:
            import vllm  # noqa: F401
            import torch
            backend = "vllm" if torch.cuda.is_available() else "hf"
        except Exception:
            backend = "hf"

    if backend == "vllm":
        try:
            return _generate_vllm(question, schema, base_model, adapter_dir, cfg)
        except Exception as e:
            print(f"[inference] vLLM failed ({e}); falling back to transformers.")
            return _generate_hf(question, schema, base_model, adapter_dir, cfg, stream=stream)
    return _generate_hf(question, schema, base_model, adapter_dir, cfg, stream=stream)


if __name__ == "__main__":
    demo_schema = (
        "Node labels: Movie {title: STRING, released: INTEGER}, "
        "Person {name: STRING, born: INTEGER}\n"
        "Relationships: (Person)-[:ACTED_IN]->(Movie), "
        "(Person)-[:DIRECTED]->(Movie)"
    )
    print(generate_cypher(
        "Which movies did Tom Hanks act in?",
        schema=demo_schema,
    ))
