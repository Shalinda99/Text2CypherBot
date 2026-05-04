# Text2CypherBot — Natural Language → Cypher

A minimal, end-to-end project that fine-tunes a small open LLM with **LoRA**
on the [`neo4j/text2cypher-2024v1`](https://huggingface.co/datasets/neo4j/text2cypher-2024v1)
dataset so that, given a graph schema and a question in plain English, the
model emits a syntactically correct **Cypher** query.

Mirrors the structure of the sibling `Dopplebot/` project: data → fine-tune
→ inference → CLI.

---

## What's inside

```
Text2CypherBot/
├── data/                       # generated chat-format JSONL (after step 2)
├── src/
│   ├── prepare_data.py         # downloads the HF dataset, emits chat JSONL
│   ├── finetune.py             # LoRA fine-tunes a small base model
│   ├── inference.py            # loads base + adapter, exposes generate_cypher()
│   └── app.py                  # CLI loop (NL question -> Cypher)
├── requirements.txt
└── README.md
```

**Stack**: Python · HF Transformers · PEFT (LoRA) · TRL · Datasets · vLLM
(optional, fast inference) · Modal (optional, serverless training).

---

## 1. Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# The dataset is gated; you must accept the terms on the HF page first,
# then log in:
huggingface-cli login
```

A GPU is strongly recommended for training. Inference of the default
1.5B model works on CPU but will be slow.

---

## 2. Build the training set

```bash
python src/prepare_data.py \
    --output data/text2cypher_train.jsonl \
    --max_examples 20000        # omit for the full split
```

Each line of the resulting JSONL is one chat-format example:

```json
{"messages": [
  {"role": "system",    "content": "You are an expert Neo4j Cypher query generator..."},
  {"role": "user",      "content": "Schema:\n<...>\n\nQuestion:\nWhich movies did Tom Hanks act in?"},
  {"role": "assistant", "content": "MATCH (p:Person {name: 'Tom Hanks'})-[:ACTED_IN]->(m:Movie) RETURN m.title"}
]}
```

This is exactly the format `finetune.py` expects.

---

## 3. Fine-tune (LoRA)

Local training (default base: `Qwen/Qwen2.5-1.5B-Instruct`):

```bash
python src/finetune.py \
    --base_model Qwen/Qwen2.5-1.5B-Instruct \
    --data_path data/text2cypher_train.jsonl \
    --output_dir checkpoints/text2cypher-lora \
    --max_steps 1500
```

This saves the **LoRA adapter** (~30-60 MB) to
`checkpoints/text2cypher-lora/`. The base model itself is never modified.

Want a stronger model? Swap in any chat-tuned HF model with code prior:

```bash
python src/finetune.py --base_model Qwen/Qwen2.5-Coder-7B-Instruct
```

### Optional — train on Modal (serverless GPU)

```bash
modal run src/finetune.py
```

The adapter is written to a Modal Volume named `text2cypher-checkpoints`.
Download it locally with:

```bash
modal volume get text2cypher-checkpoints text2cypher-lora-qwen-1_5b ./checkpoints/
```

---

## 4. Run the CLI

```bash
python src/app.py
```

You'll get an interactive loop. Optionally pass a schema file that will
be reused for every question:

```bash
python src/app.py --schema_file my_schema.txt
```

Or type `:schema` at any prompt to paste one interactively (terminate with
a line containing only `END`).

```
you  > Which movies did Tom Hanks act in?
cypher >
MATCH (p:Person {name: 'Tom Hanks'})-[:ACTED_IN]->(m:Movie)
RETURN m.title
```

### Useful flags

| Flag                | Default                                  | Notes                              |
|---------------------|------------------------------------------|------------------------------------|
| `--base_model`      | `Qwen/Qwen2.5-1.5B-Instruct`             | Must match the one used in training |
| `--adapter_dir`     | `checkpoints/text2cypher-lora`           | LoRA adapter directory              |
| `--temperature`     | `0.1`                                    | Near-deterministic — we want correctness |
| `--max_new_tokens`  | `384`                                    | Cap on generated Cypher length      |
| `--backend`         | `auto` (vllm > hf)                       | Force `hf` if vLLM misbehaves       |
| `--schema_file`     | _(none)_                                 | Static schema reused for every Q    |
| `--no_schema`       | _(off)_                                  | Skip schema entirely                |

---

## 5. Programmatic use

```python
from src.inference import generate_cypher

cypher = generate_cypher(
    "Top 5 most-recent movies released after 2010",
    schema="Node labels: Movie {title, released} ...",
)
print(cypher)
```

---

## 6. Design notes

- **Why LoRA?** Tiny adapter (tens of MB) instead of a full fine-tune;
  trains on a single mid-range GPU in well under an hour.
- **Why target MLP layers too** (vs Dopplebot which only adapts q/k/v/o)?
  Cypher generation is a *capability* task, not just style transfer — we
  need more representational change, so we add `gate/up/down_proj` to the
  LoRA target list.
- **Why low temperature at inference?** SQL/Cypher is unforgiving:
  one wrong relationship type and the query fails. We want the model's
  most confident token at every step, not creativity.
- **Why Qwen2.5-1.5B-Instruct by default?** Strong code prior, runs on
  modest hardware. Swap in `Qwen2.5-Coder-7B-Instruct` for big quality
  jumps once you have the GPU memory.

---

## 7. Quick end-to-end

```bash
pip install -r requirements.txt
huggingface-cli login
python src/prepare_data.py --max_examples 20000
python src/finetune.py --max_steps 1500
python src/app.py
```

That's the whole demo.
