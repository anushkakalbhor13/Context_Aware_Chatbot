# Context‑Aware Chatbot with Memory

A production‑ready conversational chatbot that:
- Remembers recent turns (sliding memory buffer)
- Generates natural replies with GPT‑2/DistilGPT2
- Answers “what is … / who is …” and basic GK using concise Wikipedia summaries
- Ships with a FastAPI backend and a minimal web chat UI

![Python](https://img.shields.io/badge/Python-3.12%2B-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-API-green) ![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-orange)

---

## Table of Contents
- Features
- Architecture
- Quickstart
- Datasets
- Preprocessing
- Training
- Run the API + Web UI
- API Examples
- Configuration
- Project Structure
- Troubleshooting
- Acknowledgments & License

## Features
- Contextual memory: keeps the last N user/assistant turns per session
- Human‑friendly output: tuned decoding + post‑processing to avoid special tokens
- High‑precision answers for simple facts via Wikipedia REST API
- Lightweight web UI served from the same FastAPI app

## Architecture (high‑level)
```mermaid
flowchart LR
  UI[Web UI] -- JSON /chat --> API
  API -- heuristics --> Router[Intent Router]
  Router -- GK/Defs --> Wiki[Wikipedia Summary]
  Router -- else --> Gen[GPT‑2 Generator]
  Mem[Memory Buffer] <--> API
  Gen <--> Mem
  Wiki --> API --> UI
  Gen --> API --> UI
```

## Quickstart
- Prerequisites: Python 3.12+, pip; optional GPU for training
- Create venv and install deps (Windows PowerShell):
  - `py -3.12 -m venv .venv`
  - `.\.venv\Scripts\Activate`
  - `pip install -r requirements.txt`
- Run instantly (no training) using DistilGPT2:
  - `setx CHATBOT_MODEL_DIR distilgpt2` (or `$env:CHATBOT_MODEL_DIR="distilgpt2"` for current session)
  - `setx CHATBOT_TOKENIZER_DIR distilgpt2`
  - `python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000`
  - Open http://127.0.0.1:8000

## Datasets
- Cornell Movie Dialogs (manual download):
  - Place files at:
    - `data/raw/cornell/movie_lines.txt`
    - `data/raw/cornell/movie_conversations.txt`
  - Source: https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html
- Optional expansions for better coverage:
  - DailyDialog (auto‑downloaded by our loader)
  - SQuAD v1.1 (train/dev JSON auto‑downloaded by our loader)

## Preprocessing
- Cornell only:
  - `python -m src.preprocess --cornell_root data/raw/cornell --output_dir data/processed --context_turns 4`
- Bigger dataset (Cornell + DailyDialog + SQuAD):
  - `python -m src.preprocess_plus --use_dailydialog --use_squad --use_cornell --cornell_root data/raw/cornell --output_dir data/processed_big --context_turns 4`
- If downloads are blocked:
  - Put DailyDialog zip at `data/raw/dailydialog.zip`
  - Put SQuAD `train-v1.1.json` and `dev-v1.1.json` under `data/raw/squad/`

## Training
- Edit `config/config.yaml` (set `paths.processed_dir` to `data/processed` or `data/processed_big`)
- Train GPT‑2:
  - `python -m src.train_gpt2 --config config/config.yaml`
- The fine‑tuned model is saved under `paths.output_dir` (default `models/gpt2-cornell`) and tokenizer under `paths.tokenizer_dir`.

## Run the API + Web UI
- Quick start (DistilGPT2):
  - `setx CHATBOT_MODEL_DIR distilgpt2` (or set env for current shell)
  - `setx CHATBOT_TOKENIZER_DIR distilgpt2`
- Use your fine‑tuned model:
  - `setx CHATBOT_MODEL_DIR models\gpt2-cornell`
  - `setx CHATBOT_TOKENIZER_DIR models\tokenizer`
- Launch:
  - `python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000`
- Open http://127.0.0.1:8000 and chat; click “Reset” to clear session memory.

## API Examples
- PowerShell:
  - `Invoke-RestMethod -Uri 'http://127.0.0.1:8000/chat' -Method POST -ContentType 'application/json' -Body '{"session_id":"test","message":"hello"}'`
- curl:
  - `curl -s http://127.0.0.1:8000/chat -H 'Content-Type: application/json' -d '{"session_id":"test","message":"hello"}'`

## Configuration
Key knobs in `config/config.yaml`:
- `context_turns`: number of turns kept in memory/prompt
- `max_length`: max sequence length for tokenization
- `train.*`: epochs, batch size, lr, warmup, logging/eval/save steps, fp16
- `paths.*`: processed dataset dir, model output dir, tokenizer dir, cache dir

## Project Structure
```
.
├─ config/
├─ data/
│  ├─ raw/
│  └─ processed*/
├─ models/
├─ src/
│  ├─ api/              # FastAPI app + static UI
│  ├─ data/             # dataset loaders (Cornell, DailyDialog, SQuAD)
│  ├─ inference/        # generation utilities
│  ├─ memory/           # conversation memory buffer
│  ├─ rag/              # Wikipedia summary retrieval
│  └─ utils/            # tokens, formatting, cleaning, intents
├─ REPORT.md
├─ docs/REPORT_DETAILED.md
└─ report.txt
```

## Troubleshooting
- `ModuleNotFoundError: src`: run modules with `python -m`, e.g., `python -m src.preprocess ...`
- Port busy: change `--port` or stop the existing server
- GPU/CPU OOM: reduce `max_length` and/or batch size; enable gradient accumulation
- Wikipedia errors: ensure internet access; otherwise the bot falls back to the generator

## Acknowledgments & License
- Data: Cornell Movie Dialogs, DailyDialog, SQuAD v1.1
- Built with FastAPI and Hugging Face Transformers
- License: choose an OSI license suitable for your repo (e.g., MIT). Add a LICENSE file before publishing.
