"""Hugging Face Spaces entry point (also works locally: python spaces_app.py).

Spaces runs this file and expects a Gradio server on 0.0.0.0:7860. Unlike
Vercel, a Space is a long-running server, so Gradio's queue and token
streaming stay on.
"""

import os

import gradio as gr

from app.ui import build_ui

demo = build_ui()

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=8).launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("PORT", "7860")),
        theme=gr.themes.Soft(),
        ssr_mode=False,
    )
