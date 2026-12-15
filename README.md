# Hodgkin-Huxley agent

An LLM agent that runs Hodgkin-Huxley neuron simulations from a research question and answers from the results. Every simulation gets a run ID and a log record that says where each parameter value came from (the user, the model, a paper, or a default). Reading parameters out of papers into the JSON files the simulator uses is in progress.

## Where things are

- **`hh-tool-sim/`**: the project. The simulator, the tool the agent calls, the agent itself, the paper JSON files, tests and evals. Start with [`hh-tool-sim/README.md`](hh-tool-sim/README.md).
- **`legacy_rag/`**: an earlier stand-in RAG over PDFs (Docling, Chroma, Ollama), kept for reference and to copy code from. It will be replaced by another RAG. It has its own README, and its scripts and tests are run from inside that folder.

NOTE: `hh-tool-sim/` will later be flattened into the root. 

## Quick start

```
cd hh-tool-sim
source ../.env          # hosted model settings; skip to use local Ollama (see hh-tool-sim/README.md)
python -m agent.chat
```

The `.env` file lives at the repo root, is git-ignored, and holds `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`.
