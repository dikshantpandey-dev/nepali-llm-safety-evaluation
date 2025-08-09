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


