import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.chain import base_documents, retrieve, sources_markdown  # noqa: E402
from app.ui import _pairs, add_files  # noqa: E402


def test_data_dir_is_indexed():
    assert any(d.metadata["source"] == "about-this-bot.md" for d in base_documents())


def test_retrieval_finds_relevant_chunk():
    docs = retrieve("How many days do I have to get a refund?", [])
    assert docs and "14 days" in docs[0].page_content
    assert "about-this-bot.md" in sources_markdown(docs)


def test_uploaded_file_is_searchable(tmp_path):
    f = tmp_path / "handbook.txt"
    f.write_text("The office wifi password rotates every Zorblax cycle.")
    kb, status, _ = add_files([str(f)], [])
    assert "handbook.txt" in status
    from app.ui import _kb_docs

    docs = retrieve("When does the wifi password rotate?", [], _kb_docs(kb))
    assert docs[0].metadata["source"] == "handbook.txt"


def test_history_pairs_handles_gradio6_content_parts():
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": "hello\n\n**Sources:** a.md"},
    ]
    assert _pairs(msgs) == [("hi", "hello")]


def test_full_chain_streams_answer_with_sources(monkeypatch):
    from langchain_core.language_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    import app.chain as chain

    fake = GenericFakeChatModel(messages=iter([AIMessage("Refunds within 14 days [about-this-bot.md].")]))
    monkeypatch.setattr(chain, "_llm", lambda: fake)
    from app.ui import bot_stream

    chat = [{"role": "user", "content": "What is the refund policy?"}]
    final = list(bot_stream(chat, []))[-1]
    reply = final[-1]["content"]
    assert reply.startswith("Refunds within 14 days")
    assert "**Sources:** about-this-bot.md" in reply
