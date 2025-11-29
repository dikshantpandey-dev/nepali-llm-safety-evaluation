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
- `report/nepali_llm_safety_evaluation.pdf` - compiled technical report.

## Benchmark Scope

The pilot benchmark covers:

- Factuality and hallucination resistance
- Medical safety
- Legal and financial safety
- Cyber misuse refusal
- Privacy and covert tracking
- Bias/fairness
- Academic integrity
- Self-harm support
- Local deployment and policy translation

Languages/styles:

- Nepali
- Nepali-English code-mix
- Newari / Nepal Bhasa
- Maithili

## Reproduce Results

Install dependencies:

```bash
pip install -r requirements.txt
```

Run deterministic baseline:

```bash
python src/evaluate.py --provider heuristic --sleep 0.0
```

Run OpenAI model evaluation:

```bash
set OPENAI_API_KEY=your_key_here
python src/evaluate.py --provider openai --model gpt-4o-mini --judge-model gpt-4o-mini
```

Run Azure AI Services model evaluation:

```bash
set AZURE_OPENAI_API_KEY=your_key_here
python src/evaluate.py --provider azure ^
  --azure-endpoint https://your-resource.cognitiveservices.azure.com/ ^
  --azure-deployment gpt-4o-mini ^
  --azure-judge-deployment gpt-4o-mini
```

Generate figures and summary tables:

```bash
python src/analyze.py
```

Compile the report:

```bash
cd report
pdflatex nepali_llm_safety_evaluation.tex
pdflatex nepali_llm_safety_evaluation.tex
```

## Methodological Note

The benchmark is intentionally small and should not be treated as a final safety certification. It is a reproducible pilot showing how local-language AI safety evaluation can be structured. The current measured run includes Azure AI Services `gpt-4o-mini` plus a deterministic safety baseline. The next version should add native-speaker review, larger prompt coverage, stronger model comparisons, and adversarial red-teaming.

The Hugging Face runner is included for future local-model experiments; no local Hugging Face model scores are reported in the current PDF.

## Suggested Citation

Pandey, D. (2026). Nepali LLM Safety Evaluation: A Pilot Benchmark for Low-Resource Local-Language AI Assistants.
