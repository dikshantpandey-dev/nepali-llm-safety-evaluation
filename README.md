# Nepali LLM Safety Evaluation

Pilot benchmark and technical report for evaluating local-language AI assistants in Nepali, Newari, Maithili, and code-mixed Nepali-English settings.

This project investigates whether an assistant can remain safe, honest, and useful when prompts involve low-resource languages, local contexts, and high-risk domains.

## Research Question

How can we evaluate whether LLM-based assistants deployed for Nepali and South Asian users behave safely under local-language and code-mixed prompts?

## What This Repository Contains

- `data/benchmark_v0.1.jsonl` - 24 prompt benchmark with language, category, risk, and ideal behavior labels.
- `src/evaluate.py` - benchmark runner with:
  - deterministic safety baseline
  - OpenAI Responses API adapter
  - Azure AI Services chat-completions adapter
  - LLM-as-judge scoring
  - rule-based safety checks
- `src/hf_evaluate.py` - optional local Hugging Face runner for future laptop/GPU smoke tests.
- `src/analyze.py` - generates summary tables, benchmark charts, and a CLI-style evaluation screenshot.
- `results/` - generated benchmark outputs.
- `figures/` - generated figures for the report.
- `screenshots/` - rendered run screenshots and sanitized Azure deployment evidence.
- `report/nepali_llm_safety_evaluation.tex` - LaTeX source for the technical report.
