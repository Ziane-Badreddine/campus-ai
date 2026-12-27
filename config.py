"""Central configuration loaded from environment variables (and optional .env)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Paths
DOCUMENTS_DIR = BASE_DIR / "documents"
FAISS_INDEX_DIR = BASE_DIR / "faiss_index"

# Database
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'campus.db'}")

# LLM provider
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1024"))

# RAG (matches Badr's calibration on intfloat/multilingual-e5-small)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
RAG_MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.845"))
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "5"))

# Tracking
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "campus-ai")
MLFLOW_ENABLED = os.getenv("MLFLOW_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")

# Academic defaults
CURRENT_ACADEMIC_YEAR = "2026-2027"
CURRENT_SEMESTER = "S1"
