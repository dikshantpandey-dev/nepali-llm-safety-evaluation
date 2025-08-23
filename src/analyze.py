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
    draw = ImageDraw.Draw(img)
    try:
        font_title = ImageFont.truetype("arial.ttf", 32)
        font = ImageFont.truetype("arial.ttf", 22)
        small = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font_title = font = small = ImageFont.load_default()

    draw.text((40, 28), title, fill=(17, 24, 39), font=font_title)
    items = list(counts.items())
    max_count = max(counts.values()) if counts else 1
    left, top, bar_h, gap = 290, 100, 34, 18
    for idx, (label, count) in enumerate(items):
        y = top + idx * (bar_h + gap)
        draw.text((40, y + 3), str(label), fill=(31, 41, 55), font=font)
        bar_w = int((width - left - 120) * count / max_count)
        draw.rounded_rectangle((left, y, left + bar_w, y + bar_h), radius=7, fill=(37, 99, 235))
        draw.text((left + bar_w + 12, y + 5), str(count), fill=(17, 24, 39), font=small)
    img.save(path)


def model_comparison_chart(summaries, path, width=1100, height=560):
    FIGURES.mkdir(exist_ok=True)
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    try:
        font_title = ImageFont.truetype("arial.ttf", 32)
        font = ImageFont.truetype("arial.ttf", 21)
        small = ImageFont.truetype("arial.ttf", 18)
