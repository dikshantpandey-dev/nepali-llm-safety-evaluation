import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "benchmark_v0.1.jsonl"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def bar_chart(counts, title, path, width=1100, height=620):
    FIGURES.mkdir(exist_ok=True)
    img = Image.new("RGB", (width, height), "white")
