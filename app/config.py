"""Central configuration, read from environment variables (and .env locally)."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent

# --- LLM (DeepSeek) ---------------------------------------------------------
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))

# --- Knowledge base -----------------------------------------------------------
# Files in this folder are indexed at startup and shared by every user.
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT_DIR / "data"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "4"))
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "6"))

# --- Runtime ------------------------------------------------------------------
# Vercel sets VERCEL=1. Serverless instances don't share memory, so we turn off
# Gradio's queue (and therefore token streaming) and keep per-user state in the
# browser instead of on the server.
SERVERLESS = os.getenv("VERCEL") == "1" or os.getenv("SERVERLESS") == "1"

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown", ".docx", ".csv", ".json"}
