---
title: Docs Chatbot
emoji: 📄
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: spaces_app.py
pinned: false
short_description: Chat with your documents using LangChain and DeepSeek
---

# 📄 Docs Chatbot (LangChain + DeepSeek + Gradio)

A chatbot that answers questions from your own files. Retrieval-augmented generation (RAG) with
**LangChain**, the **DeepSeek** API and a **Gradio** UI. It deploys to **Hugging Face Spaces**
(recommended) or **Vercel**.

> The block at the top of this file is the Hugging Face Space configuration. Keep it when editing.

```
question ─► BM25 retriever (data/ + your uploads) ─► top-k chunks ─► DeepSeek (LangChain) ─► answer + sources
```

## Features

- Chat with any PDF, DOCX, TXT, MD, CSV or JSON file.
- **Built-in knowledge base:** everything in `data/` is indexed at startup and shared by all users.
- **Per-user uploads** from the UI. They are stored in the user's browser, so the server stays stateless.
- Answers cite their source files and pages. Follow-up questions use chat history.
- Token streaming when run locally. On Vercel, replies arrive as one message (see below).

## Project structure

```
app/
  config.py      # env-driven settings
  loaders.py     # file → LangChain Documents → chunks
  retriever.py   # BM25 retriever (LangChain BaseRetriever)
  chain.py       # prompt | ChatDeepSeek | parser, plus sources
  ui.py          # Gradio Blocks UI
api/index.py     # FastAPI + Gradio ASGI app (Vercel entry point)
main.py          # local runner (FastAPI + uvicorn)
spaces_app.py    # Hugging Face Spaces entry point
data/            # put your knowledge-base files here
tests/           # pytest (no API key needed; the LLM is faked)
vercel.json
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put your DEEPSEEK_API_KEY in .env
python main.py                # http://localhost:7860
```

Run the tests with `pip install pytest && pytest -q`.

To try Vercel mode locally (no queue, no streaming), run `SERVERLESS=1 python main.py`.

## Add your documents

Drop files into `data/` and restart the app, or redeploy. Delete the sample `data/about-this-bot.md`.

## Push to GitHub

```bash
git remote add origin https://github.com/<you>/docs-chatbot.git
git push -u origin main
```

## Deploy to Hugging Face Spaces (recommended)

A Space is a long-running server, so answers stream word by word and uploads are not limited to 4.5 MB.

1. On huggingface.co, choose **New → Space**. Pick the **Gradio** SDK and the free **CPU basic** hardware.
2. In the Space, open **Settings → Variables and secrets → New secret**. Add `DEEPSEEK_API_KEY`.
3. Upload the code with the Hugging Face CLI (`pip install huggingface_hub`, then `hf auth login`):

   ```bash
   hf upload <you>/<space-name> . . --repo-type space --exclude ".venv/*" ".env" ".git/*" "tests/*"
   ```

The Space installs `requirements.txt`, runs `spaces_app.py`, and serves the app at
`https://huggingface.co/spaces/<you>/<space-name>`. Free Spaces sleep after 48 hours without
visitors and wake on the next visit, which takes about a minute.

## Deploy to Vercel

1. In Vercel, choose **Add New → Project** and import the GitHub repo. No framework preset or build command is needed.
2. Under **Settings → Environment Variables**, add `DEEPSEEK_API_KEY` (and optionally `DEEPSEEK_MODEL`).
3. Deploy. `vercel.json` routes every request to `api/index.py`, which serves the Gradio app.

Alternatively, use the CLI: `npm i -g vercel && vercel --prod`.

### Notes on Vercel (serverless)

Vercel runs the app as stateless functions that can scale across many instances. Because of that, the app does three things differently when `VERCEL=1`:

- Gradio's queue is turned off, so each event is a plain HTTP request. Token streaming is also off, so answers appear all at once.
- Uploaded files are parsed into chunks stored in the browser (`gr.BrowserState`). The limit is about 1.5 MB of text per user. Larger or permanent documents belong in `data/`.
- An upload can rarely land on a different instance than the one that processes it. The UI then says "upload expired, please try again".

The deploy bundle is about 270 MB, which is under Vercel's 500 MB Python limit. If you add heavy libraries, check the size with `VERCEL_ANALYZE_BUILD_OUTPUT=1`.

If you want streaming and server-side uploads, the same code runs unchanged on a long-running host such as Hugging Face Spaces, Render or Railway with `python main.py`.

## Why BM25 instead of embeddings?

DeepSeek doesn't offer an embeddings API, and local embedding models (torch) are too big for a Vercel function. BM25 keyword search is fast and free, and it works well for document Q&A. To switch to semantic search, add an embeddings provider and a vector store, then replace `BM25DocRetriever` in `app/chain.py`. The rest of the chain stays the same.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DEEPSEEK_API_KEY` | — | **Required.** Your DeepSeek API key |
| `DEEPSEEK_MODEL` | `deepseek-chat` | Or `deepseek-reasoner` |
| `TEMPERATURE` | `0.2` | |
| `TOP_K` | `4` | Chunks sent to the model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Characters |
| `MAX_HISTORY_TURNS` | `6` | Turns of history sent to the model |
| `DATA_DIR` | `./data` | Knowledge-base folder |
