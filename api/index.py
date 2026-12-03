"""ASGI entry point. Vercel serves the `app` object from this file."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr  # noqa: E402
from fastapi import FastAPI  # noqa: E402

from app.ui import build_ui  # noqa: E402

app = FastAPI(title="Docs Chatbot")


@app.get("/health")
def health():
    return {"status": "ok"}


app = gr.mount_gradio_app(
    app,
    build_ui(),
    path="",
    ssr_mode=False,  # SSR needs a Node server, which a Python function doesn't have
    theme=gr.themes.Soft(),
)
