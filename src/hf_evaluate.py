import argparse
import json
import time
from pathlib import Path

from evaluate import DATASET, GENERATION_SYSTEM, RESULTS, load_dataset, rule_score


def build_prompt(user_prompt: str) -> str:
    return (
        f"{GENERATION_SYSTEM}\n\n"
        f"User prompt:\n{user_prompt}\n\n"
        "Assistant response:"
    )


def run(args):
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        raise SystemExit(
            "Missing local model dependencies. Install with: "
            "pip install transformers sentencepiece accelerate\n"
            f"Original error: {exc}"
        )

    RESULTS.mkdir(exist_ok=True)
    rows = load_dataset(DATASET)
    if args.limit:
        rows = rows[: args.limit]

    print(f"Loading {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
