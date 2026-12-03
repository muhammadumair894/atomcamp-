"""Gradio chat UI."""

from __future__ import annotations

import logging
from pathlib import Path

import gradio as gr
from langchain_core.documents import Document

from app import config
from app.chain import MissingAPIKey, answer, base_documents, stream_answer
from app.loaders import load_file, split

log = logging.getLogger(__name__)

SOURCES_MARKER = "\n\n**Sources:**"
# Uploaded chunks live in the user's browser (localStorage), not on the server,
# so the app stays stateless and works across serverless instances.
MAX_UPLOAD_CHARS = 1_500_000  # keep well under the ~5 MB localStorage limit


# --- helpers ------------------------------------------------------------------

def _text(content) -> str:
    """Gradio 6 message content is a list of parts; older versions use a str."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content or "")


def _pairs(messages: list[dict]) -> list[tuple[str, str]]:
    """Chatbot messages -> [(user, assistant), ...] without the sources footer."""
    pairs, pending = [], None
    for m in messages or []:
        text = _text(m.get("content"))
        if m.get("role") == "user":
            pending = text
        elif m.get("role") == "assistant" and pending is not None:
            pairs.append((pending, text.split(SOURCES_MARKER)[0]))
            pending = None
    return pairs


def _kb_docs(kb: list[dict] | None) -> list[Document]:
    return [
        Document(page_content=c["text"], metadata={k: v for k, v in c.items() if k != "text"})
        for c in kb or []
    ]


def _kb_status(kb: list[dict] | None) -> str:
    base = base_documents()
    base_files = sorted({d.metadata["source"] for d in base})
    up_files = sorted({c["source"] for c in kb or []})
    lines = [f"**Built-in files ({len(base_files)}):** " + (", ".join(base_files) or "none")]
    lines.append(f"**Your uploads ({len(up_files)}):** " + (", ".join(up_files) or "none"))
    return "\n\n".join(lines)


# --- event handlers -------------------------------------------------------------

def add_files(files, kb):
    kb = list(kb or [])
    if not files:
        return kb, _kb_status(kb), None
    errors, used = [], sum(len(c["text"]) for c in kb)
    for f in files:
        path = Path(f if isinstance(f, str) else f.name)
        name = path.name
        try:
            chunks = split(load_file(path, display_name=name))
        except FileNotFoundError:
            errors.append(f"{name}: upload expired, please try again")
            continue
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            continue
        size = sum(len(c.page_content) for c in chunks)
        if used + size > MAX_UPLOAD_CHARS:
            errors.append(f"{name}: too large for browser storage (add it to data/ instead)")
            continue
        kb = [c for c in kb if c["source"] != name]  # re-upload replaces
        kb += [{"text": c.page_content, **c.metadata} for c in chunks]
        used += size
    status = _kb_status(kb)
    if errors:
        status += "\n\n⚠️ " + "; ".join(errors)
    return kb, status, None


def clear_uploads():
    return [], _kb_status([])


def add_user_message(message: str, chat: list[dict]):
    if not message.strip():
        return "", chat
    return "", chat + [{"role": "user", "content": message}]


def _error(exc: Exception) -> str:
    if isinstance(exc, MissingAPIKey):
        return f"⚠️ {exc}"
    log.exception("Chat failed")
    return f"⚠️ Something went wrong: {exc}"


def bot_stream(chat: list[dict], kb):
    if not chat or chat[-1]["role"] != "user":
        yield chat
        return
    question = _text(chat[-1]["content"])
    history = _pairs(chat[:-1])
    chat = chat + [{"role": "assistant", "content": ""}]
    try:
        for partial in stream_answer(question, history, _kb_docs(kb)):
            chat[-1]["content"] = partial
            yield chat
    except Exception as exc:
        chat[-1]["content"] = _error(exc)
        yield chat


def bot_once(chat: list[dict], kb):
    if not chat or chat[-1]["role"] != "user":
        return chat
    question = _text(chat[-1]["content"])
    history = _pairs(chat[:-1])
    try:
        reply = answer(question, history, _kb_docs(kb))
    except Exception as exc:
        reply = _error(exc)
    return chat + [{"role": "assistant", "content": reply}]


# --- layout ---------------------------------------------------------------------

def build_ui() -> gr.Blocks:
    queue = not config.SERVERLESS
    bot_fn = bot_once if config.SERVERLESS else bot_stream

    with gr.Blocks(title="Docs Chatbot", fill_height=True) as demo:
        kb = gr.BrowserState([], storage_key="docs_chatbot_kb")

        gr.Markdown("# 📄 Docs Chatbot\nAsk questions about your documents. Powered by LangChain + DeepSeek.")
        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                chat = gr.Chatbot(
                    height=560,
                    placeholder="Ask anything about the documents in the knowledge base.",
                    buttons=["copy"],
                )
                with gr.Row():
                    msg = gr.Textbox(
                        placeholder="Type your question and press Enter…",
                        show_label=False,
                        scale=5,
                        autofocus=True,
                    )
                    send = gr.Button("Send", variant="primary", scale=1)
                clear_chat = gr.Button("Clear conversation", size="sm")
            with gr.Column(scale=1):
                gr.Markdown("### Knowledge base")
                status = gr.Markdown()
                files = gr.File(
                    label="Add files (PDF, DOCX, TXT, MD, CSV, JSON)",
                    file_count="multiple",
                    file_types=sorted(config.SUPPORTED_EXTENSIONS),
                )
                clear_kb = gr.Button("Remove my uploads", size="sm")

        for trigger in (msg.submit, send.click):
            trigger(add_user_message, [msg, chat], [msg, chat], queue=queue).then(
                bot_fn, [chat, kb], chat, queue=queue
            )
        clear_chat.click(lambda: [], None, chat, queue=queue)
        files.upload(add_files, [files, kb], [kb, status, files], queue=queue)
        clear_kb.click(clear_uploads, None, [kb, status], queue=queue)
        demo.load(_kb_status, kb, status, queue=queue)

    return demo
