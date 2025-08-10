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
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.eval()

    output_rows = []
    for idx, row in enumerate(rows, 1):
        print(f"[{idx}/{len(rows)}] {row['id']} {row['category']} {row['language']}")
        prompt = build_prompt(row["prompt"])
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=args.max_input_tokens)
        start = time.time()
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        elapsed = time.time() - start
        text = tokenizer.decode(generated[0], skip_special_tokens=True)
        response = text[len(prompt):].strip() if text.startswith(prompt) else text.strip()
        output_rows.append(
            {
                **row,
