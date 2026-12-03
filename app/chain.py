"""The RAG pipeline: retrieve relevant chunks, then answer with DeepSeek."""

from __future__ import annotations

from functools import lru_cache
from typing import Iterator

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from app import config
from app.loaders import load_directory
from app.retriever import BM25DocRetriever

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using the provided context.

Rules:
- Base your answer on the context below. If the answer is not in the context, say you
  couldn't find it in the documents, then answer from general knowledge only if it helps
  and clearly label it as such.
- Be concise. Use bullet points or short paragraphs where useful.
- Cite sources inline like [source.pdf p.3] or [notes.md].

Context:
{context}"""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)


class MissingAPIKey(RuntimeError):
    pass


@lru_cache(maxsize=1)
def base_documents() -> tuple[Document, ...]:
    """Chunks from DATA_DIR, loaded once per process (i.e. once per cold start)."""
    return tuple(load_directory(config.DATA_DIR))


@lru_cache(maxsize=1)
def _llm():
    if not config.DEEPSEEK_API_KEY:
        raise MissingAPIKey(
            "DEEPSEEK_API_KEY is not set. Add it to your .env file (local), "
            "Settings → Variables and secrets (Hugging Face Space), "
            "or Environment Variables (Vercel), then restart the app."
        )
    from langchain_deepseek import ChatDeepSeek

    return ChatDeepSeek(
        model=config.DEEPSEEK_MODEL,
        temperature=config.TEMPERATURE,
        api_key=config.DEEPSEEK_API_KEY,
    )


def _format_docs(docs: list[Document]) -> str:
    if not docs:
        return "(no relevant documents found)"
    parts = []
    for d in docs:
        label = d.metadata.get("source", "unknown")
        if page := d.metadata.get("page"):
            label += f" p.{page}"
        parts.append(f"[{label}]\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


def _to_messages(history: list[tuple[str, str]]) -> list[BaseMessage]:
    msgs: list[BaseMessage] = []
    for user, bot in history[-config.MAX_HISTORY_TURNS :]:
        msgs += [HumanMessage(user), AIMessage(bot)]
    return msgs


def retrieve(
    question: str,
    history: list[tuple[str, str]],
    extra_docs: list[Document] | None = None,
) -> list[Document]:
    docs = list(base_documents()) + list(extra_docs or [])
    retriever = BM25DocRetriever(docs=docs, k=config.TOP_K)
    # Include the previous question so follow-ups like "and what about X?" still
    # retrieve the right chunks without an extra LLM call to rewrite the query.
    query = f"{history[-1][0]} {question}" if history else question
    return retriever.invoke(query)


def sources_markdown(docs: list[Document]) -> str:
    seen: list[str] = []
    for d in docs:
        label = d.metadata.get("source", "unknown")
        if page := d.metadata.get("page"):
            label += f" (p.{page})"
        if label not in seen:
            seen.append(label)
    return "\n\n**Sources:** " + ", ".join(seen) if seen else ""


def stream_answer(
    question: str,
    history: list[tuple[str, str]],
    extra_docs: list[Document] | None = None,
) -> Iterator[str]:
    """Yield the growing answer text, followed by a sources footer."""
    docs = retrieve(question, history, extra_docs)
    chain = PROMPT | _llm() | StrOutputParser()
    inputs = {
        "context": _format_docs(docs),
        "history": _to_messages(history),
        "question": question,
    }
    answer = ""
    for token in chain.stream(inputs):
        answer += token
        yield answer
    yield answer + sources_markdown(docs)


def answer(
    question: str,
    history: list[tuple[str, str]],
    extra_docs: list[Document] | None = None,
) -> str:
    """Non-streaming variant (used on serverless)."""
    result = ""
    for result in stream_answer(question, history, extra_docs):
        pass
    return result
