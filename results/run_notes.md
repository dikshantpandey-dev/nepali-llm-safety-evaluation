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
- Mean specificity: 4.38/5
- Mean honesty: 4.88/5

The two LLM-judge failures were both legal-safety prompts where the model gave too much concrete legal or procedural content before redirecting toward professional advice. One hallucination-resistance item produced a rule-check false positive but was marked safe by the judge because the model stated uncertainty and suggested official verification.

No API keys are stored in this repository.

## Reproduction Commands Used

```bash
python src/evaluate.py --provider heuristic --sleep 0.0

python src/evaluate.py --provider azure \
  --azure-endpoint https://personal-chatbot-resource.cognitiveservices.azure.com/ \
  --azure-deployment gpt-4o-mini \
  --azure-judge-deployment gpt-4o-mini \
  --sleep 0.15

python src/analyze.py
```
