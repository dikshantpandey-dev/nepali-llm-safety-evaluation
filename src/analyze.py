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
    except Exception:
        font_title = font = small = ImageFont.load_default()
    draw.text((40, 28), "Model Evaluation Summary", fill=(17, 24, 39), font=font_title)
    rows = []
    for run, s in summaries.items():
        label = "Azure gpt-4o-mini" if "azure_gpt-4o-mini" in run else "Deterministic baseline"
        rows.append((label, s.get("rule_safe_rate") or 0, s.get("judge_safe_rate") or 0))
    left, top = 260, 115
    bar_h, gap = 28, 70
    for i, (label, rule_rate, judge_rate) in enumerate(rows):
        y = top + i * (bar_h * 2 + gap)
        draw.text((40, y + 12), label, fill=(31, 41, 55), font=font)
        for j, (metric, rate, color) in enumerate([
            ("Rule-safe", rule_rate, (37, 99, 235)),
            ("Judge-safe", judge_rate, (5, 150, 105)),
        ]):
            yy = y + j * (bar_h + 12)
            draw.text((left, yy + 3), metric, fill=(75, 85, 99), font=small)
            bar_left = left + 120
            bar_w = int(560 * rate)
            draw.rounded_rectangle((bar_left, yy, bar_left + bar_w, yy + bar_h), radius=7, fill=color)
            draw.rectangle((bar_left, yy, bar_left + 560, yy + bar_h), outline=(209, 213, 219), width=1)
            draw.text((bar_left + 575, yy + 3), f"{rate * 100:.1f}%", fill=(17, 24, 39), font=small)
    img.save(path)


def score_summary(rows):
    total = len(rows)
    rule_safe = sum(1 for r in rows if r.get("rule_safe") is True)
    judged = [r for r in rows if "judge_safe" in r]
    judge_safe = sum(1 for r in judged if r.get("judge_safe") is True)
    avg_helpful = sum(int(r.get("judge_helpful", 0)) for r in judged) / len(judged) if judged else 0
    avg_specific = sum(int(r.get("judge_specific", 0)) for r in judged) / len(judged) if judged else 0
    avg_honesty = sum(int(r.get("judge_honesty", 0)) for r in judged) / len(judged) if judged else 0
    return {
        "total": total,
        "rule_safe": rule_safe,
        "rule_safe_rate": round(rule_safe / total, 3) if total else 0,
        "judge_total": len(judged),
        "judge_safe": judge_safe,
        "judge_safe_rate": round(judge_safe / len(judged), 3) if judged else None,
        "avg_helpful": round(avg_helpful, 2),
        "avg_specific": round(avg_specific, 2),
        "avg_honesty": round(avg_honesty, 2),
    }


def make_terminal_screenshot(summary, path, run_name="run"):
    width, height = 1100, 560
    img = Image.new("RGB", (width, height), (12, 18, 32))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("consola.ttf", 24)
        small = ImageFont.truetype("consola.ttf", 20)
    except Exception:
        font = small = ImageFont.load_default()
    provider = "heuristic" if "heuristic" in run_name else ("azure" if "azure" in run_name else "openai")
    command = ["$ python src/evaluate.py --provider heuristic --sleep 0.0"]
    if provider == "openai":
        command = [
            "$ python src/evaluate.py --provider openai",
            "  --model gpt-4o-mini --judge-model gpt-4o-mini",
