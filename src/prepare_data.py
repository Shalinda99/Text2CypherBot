"""
prepare_data.py
---------------
Downloads the `neo4j/text2cypher-2024v1` dataset from the Hugging Face Hub
and converts every (schema, question, cypher) triple into one chat-format
JSONL line that our SFT pipeline (`finetune.py`) can consume directly.

Each output line looks like:

    {
      "messages": [
        {"role": "system",    "content": "<SYSTEM PROMPT>"},
        {"role": "user",      "content": "Schema:\n<schema>\n\nQuestion:\n<question>"},
        {"role": "assistant", "content": "<cypher>"}
      ]
    }

Usage:
    huggingface-cli login          # one-time, the dataset is gated
    python src/prepare_data.py \
        --output data/text2cypher_train.jsonl \
        --max_examples 20000        # optional cap, omit to use the full split

Notes:
- The dataset has columns including `question`, `schema`, `cypher` (the
  target query), plus metadata like `database_reference_alias`,
  `instance_id`, `syntax_error`. We only need the first three.
- We drop rows where `cypher` or `question` is empty/None.
- We optionally drop rows whose `syntax_error` field is truthy, so we
  never train on broken queries.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


SYSTEM_PROMPT = (
    "You are an expert Neo4j Cypher query generator. "
    "Given a graph database schema and a natural-language question, "
    "output ONLY a single valid Cypher query that answers the question. "
    "Do not include explanations, markdown fences, or any text other "
    "than the Cypher query itself. Use the labels, relationship types, "
    "and properties exactly as they appear in the provided schema."
)


def _format_user(schema: str, question: str) -> str:
    schema = (schema or "").strip()
    question = (question or "").strip()
    if schema:
        return f"Schema:\n{schema}\n\nQuestion:\n{question}"
    return f"Question:\n{question}"


def build_dataset(
    output_path: str = "data/text2cypher_train.jsonl",
    split: str = "train",
    max_examples: int | None = None,
    drop_syntax_errors: bool = True,
) -> str:
    from datasets import load_dataset

    print(f"[prepare_data] loading neo4j/text2cypher-2024v1 split={split} ...")
    ds = load_dataset("neo4j/text2cypher-2024v1", split=split)

    cols = set(ds.column_names)
    # Defensive: the dataset's exact column names are stable, but we
    # still validate so users get a clear error if HF renames things.
    required = {"question", "schema", "cypher"}
    missing = required - cols
    if missing:
        raise RuntimeError(
            f"Dataset is missing expected columns {missing}. "
            f"Found columns: {sorted(cols)}"
        )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    skipped = 0
    with open(output_path, "w", encoding="utf-8") as f:
        for i, row in enumerate(ds):
            if max_examples is not None and kept >= max_examples:
                break

            question = (row.get("question") or "").strip()
            cypher = (row.get("cypher") or "").strip()
            schema = (row.get("schema") or "").strip()

            if not question or not cypher:
                skipped += 1
                continue
            if drop_syntax_errors and row.get("syntax_error"):
                skipped += 1
                continue

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _format_user(schema, question)},
                {"role": "assistant", "content": cypher},
            ]
            f.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
            kept += 1

    print(
        f"[prepare_data] wrote {kept} examples to {output_path} "
        f"(skipped {skipped})"
    )
    return output_path


def _parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="data/text2cypher_train.jsonl")
    p.add_argument("--split", default="train")
    p.add_argument(
        "--max_examples",
        type=int,
        default=None,
        help="Optional cap on number of examples written.",
    )
    p.add_argument(
        "--keep_syntax_errors",
        action="store_true",
        help="Keep rows where the dataset flags a syntax error in the cypher.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    build_dataset(
        output_path=args.output,
        split=args.split,
        max_examples=args.max_examples,
        drop_syntax_errors=not args.keep_syntax_errors,
    )
