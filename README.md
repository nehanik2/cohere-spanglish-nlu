# Cohere Spanglish NLU

Integrating Cohere's Command model into a Spanish-English code-switched (Spanglish) natural language understanding pipeline, and comparing zero-shot LLM performance against fine-tuned transformer baselines.

## Background

This builds on [Spanglish Navigator](https://github.com/nehanik2), an end-to-end NLU pipeline for code-switched queries covering intent classification and slot prediction. The existing pipeline uses fine-tuned mBERT and XLM-RoBERTa models evaluated on intent accuracy, slot-level accuracy, and end-to-end joint accuracy. This repo explores whether Cohere's Command models can match or beat those baselines zero-shot, with the goal of exposing the best-performing configuration through an MCP-compatible tool.

## What it does

`cohere_nlu_mvp.py` sends Spanglish queries to Cohere's chat API and classifies them into intent categories using a zero-shot prompt at temperature 0.

## Setup

```bash
pip install cohere
```

Get a free trial API key at https://dashboard.cohere.com/api-keys

**macOS / Linux:**
```bash
export CO_API_KEY=your_key_here
```

**Windows (PowerShell):**
```powershell
$env:CO_API_KEY = "your_key_here"
```

## Run

```bash
python cohere_nlu_mvp.py
```

Example output:

```
QUERY                                                   INTENT
---------------------------------------------------------------------------
Donde esta el best coffee shop cerca de aqui?           find_place
Necesito directions to the airport                      get_directions
Cuanto cuesta el ticket para el museum?                 ask_price
```

## Roadmap

- [x] Zero-shot intent classification via Cohere chat API
- [ ] Align intent taxonomy with the Spanglish Navigator label set
- [ ] Add slot prediction (destination and preference slots)
- [ ] Evaluate on the Spanglish Navigator validation set and compare against mBERT / XLM-RoBERTa baselines
- [ ] Expose the pipeline as an MCP-compatible tool

## License

MIT
