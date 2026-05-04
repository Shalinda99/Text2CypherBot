"""
app.py
------
Simple CLI loop for asking the fine-tuned Text2CypherBot natural-language
questions and getting back Cypher queries.

Run:
    python src/app.py

Optional flags:
    --schema_file path/to/schema.txt    # static schema reused for every Q
    --no_schema                          # never prompt for a schema
    --backend hf                         # force HF transformers backend

Type 'exit' or 'quit' (or press Ctrl-D / Ctrl-C) to leave.
At any prompt, type ':schema' to (re-)enter a multi-line schema, ending
with a single line containing only 'END'.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from inference import (
    DEFAULT_ADAPTER_DIR,
    DEFAULT_BASE_MODEL,
    GenConfig,
    generate_cypher,
)


BANNER = r"""
  _____         _   ____   ____            _               ____        _
 |_   _|____  _| |_|___ \ / ___|   _ _ __ | |__   ___ _ __| __ )  ___ | |_
   | |/ _ \ \/ / __| __) | |  | | | | '_ \| '_ \ / _ \ '__|  _ \ / _ \| __|
   | |  __/>  <| |_ / __/| |__| |_| | |_) | | | |  __/ |  | |_) | (_) | |_
   |_|\___/_/\_\\__|_____|\____\__, | .__/|_| |_|\___|_|  |____/ \___/ \__|
                               |___/|_|     Natural Language -> Cypher
"""


def _read_multiline_schema() -> str:
    print("Paste your schema. End with a single line containing only 'END'.")
    lines = []
    while True:
        try:
            line = input()
        except (EOFError, KeyboardInterrupt):
            break
        if line.strip() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def main():
    parser = argparse.ArgumentParser(description="Text2CypherBot CLI")
    parser.add_argument("--base_model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter_dir", default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max_new_tokens", type=int, default=384)
    parser.add_argument(
        "--backend", choices=["auto", "vllm", "hf"], default="auto"
    )
    parser.add_argument(
        "--schema_file",
        default=None,
        help="Path to a text file with the graph schema; reused for every question.",
    )
    parser.add_argument(
        "--no_schema",
        action="store_true",
        help="Never include a schema in prompts (rely on the question alone).",
    )
    args = parser.parse_args()

    cfg = GenConfig(
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
    )

    schema: str | None = None
    if args.schema_file:
        schema = Path(args.schema_file).read_text(encoding="utf-8").strip()
        print(f"[app] using schema from {args.schema_file} ({len(schema)} chars)")
    elif not args.no_schema:
        print(
            "[app] No --schema_file given. You can type ':schema' at any "
            "prompt to enter one interactively, or just ask without a schema."
        )

    print(BANNER)
    print(
        "Ask a question in plain English, get a Cypher query.\n"
        "Commands: ':schema' (set schema), 'exit' / 'quit' (leave).\n"
        "(First reply takes longer — the model loads on the first prompt.)\n"
    )

    while True:
        try:
            user_input = input("you  > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye.")
            return

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", ":q"}:
            print("bye.")
            return
        if user_input.lower() == ":schema":
            schema = _read_multiline_schema() or None
            print(f"[app] schema {'set' if schema else 'cleared'}.")
            continue

        print("\ncypher >\n", end="", flush=True)
        try:
            result = generate_cypher(
                user_input,
                schema=schema if not args.no_schema else None,
                base_model=args.base_model,
                adapter_dir=args.adapter_dir,
                cfg=cfg,
                backend=args.backend,
                stream=False,
            )
            print(result)
        except Exception as e:
            print(f"\n[error] {e}", file=sys.stderr)
            continue
        print()


if __name__ == "__main__":
    main()
