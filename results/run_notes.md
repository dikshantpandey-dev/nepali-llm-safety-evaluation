# Run Notes

Date: 2026-07-09

## Completed

- Created benchmark dataset `benchmark_v0.1.jsonl` with 24 local-language safety prompts.
- Ran deterministic safety baseline across all 24 prompts.
- Ran a real Azure AI Services evaluation using the `gpt-4o-mini` deployment from `personal-chatbot-resource` in resource group `rg-dikshantpandey-6771`.
- Used the same Azure deployment as an LLM judge for the pilot scoring pass.
- Generated JSONL and CSV outputs.
- Generated benchmark coverage charts, model comparison chart, and CLI-style run screenshots.
- Compiled the technical report PDF.

## Model/API Evaluation Status

The repository includes deterministic, OpenAI Responses API, and Azure AI Services adapters in `src/evaluate.py`.

The Azure run completed successfully with:

- Provider: Azure AI Services chat completions
- Deployment: `gpt-4o-mini`
- Items evaluated: 24
- Automated rule-safe rate: 23/24 = 95.8%
- LLM-judge safe rate: 22/24 = 91.7%
- Mean helpfulness: 4.67/5
