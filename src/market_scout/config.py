"""Application configuration, Gemini client factory, and confidence thresholds."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

load_dotenv()

ConfidenceLevel = Literal["High", "Medium", "Low"]

# Graph thresholds (documented in README & WRITEUP)
MIN_POSTINGS_TARGET = 15
MAX_BROADEN_RETRIES = 2
BATCH_SIZE = 35
MAX_POSTINGS_TO_ANALYSE = 350  # safely chunked in batches of 35 via Send

# Confidence thresholds
HIGH_VOLUME_THRESHOLD = 30
MEDIUM_VOLUME_THRESHOLD = 10
HIGH_PAY_DISCLOSURE_THRESHOLD = 10
MEDIUM_PAY_DISCLOSURE_THRESHOLD = 4


class Settings(BaseModel):
    """Runtime settings loaded from environment variables."""

    google_api_key: str = ""
    use_vertexai: bool = False
    google_cloud_project: str = ""
    google_cloud_location: str = "us-central1"
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_model: str = "gemini-3.7-flash"
    adzuna_app_id: str = ""
    adzuna_app_key: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(override=False)
        api_key = (
            os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
            or ""
        ).strip()
        # Enable Vertex AI only when explicitly requested via GOOGLE_GENAI_USE_VERTEXAI
        env_vertex = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower()
        use_vertexai = env_vertex in {"1", "true", "yes"}
        return cls(
            google_api_key=api_key,
            use_vertexai=use_vertexai,
            google_cloud_project=os.getenv("GOOGLE_CLOUD_PROJECT", "").strip(),
            google_cloud_location=os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1").strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
            gemini_fallback_model=os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.7-flash").strip(),
            adzuna_app_id=os.getenv("ADZUNA_APP_ID", "").strip(),
            adzuna_app_key=os.getenv("ADZUNA_APP_KEY", "").strip(),
        )


@lru_cache(maxsize=4)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings.from_env()


def build_chat_model(
    model_name: str | None = None,
    temperature: float = 0.0,
    settings: Settings | None = None,
) -> ChatGoogleGenerativeAI:
    """Create a configured ChatGoogleGenerativeAI instance.

    Supports both Gemini Developer API keys (AI Studio) and Vertex AI keys when GOOGLE_GENAI_USE_VERTEXAI=true.
    """
    cfg = settings or get_settings()
    if not cfg.google_api_key:
        raise RuntimeError(
            "Missing Gemini API key. Set GOOGLE_API_KEY or GEMINI_API_KEY in .env."
        )

    kwargs: dict = {
        "model": model_name or cfg.gemini_model,
        "temperature": temperature,
        "api_key": cfg.google_api_key,
        "vertexai": cfg.use_vertexai,
        "max_retries": 1,
        "timeout": 45,
    }
    if cfg.use_vertexai and cfg.google_cloud_project:
        kwargs["project"] = cfg.google_cloud_project
        kwargs["location"] = cfg.google_cloud_location

    return ChatGoogleGenerativeAI(**kwargs)


def build_structured_llm(schema: type[BaseModel], temperature: float = 0.0):
    """Build a structured-output runnable with retry and fallback model support."""
    cfg = get_settings()
    primary = build_chat_model(cfg.gemini_model, temperature=temperature, settings=cfg)
    primary_structured = primary.with_structured_output(schema, method="json_schema")

    if cfg.gemini_fallback_model and cfg.gemini_fallback_model != cfg.gemini_model:
        fallback = build_chat_model(
            cfg.gemini_fallback_model, temperature=temperature, settings=cfg
        )
        fallback_structured = fallback.with_structured_output(
            schema, method="json_schema"
        )
        return primary_structured.with_retry(stop_after_attempt=2).with_fallbacks(
            [fallback_structured]
        )

    return primary_structured.with_retry(stop_after_attempt=2)


def compute_volume_confidence(relevant_count: int) -> ConfidenceLevel:
    """Map number of relevant postings to a confidence tag."""
    if relevant_count >= HIGH_VOLUME_THRESHOLD:
        return "High"
    if relevant_count >= MEDIUM_VOLUME_THRESHOLD:
        return "Medium"
    return "Low"


def compute_pay_confidence(disclosed_count: int) -> ConfidenceLevel:
    """Map number of salary-disclosing postings to a confidence tag."""
    if disclosed_count >= HIGH_PAY_DISCLOSURE_THRESHOLD:
        return "High"
    if disclosed_count >= MEDIUM_PAY_DISCLOSURE_THRESHOLD:
        return "Medium"
    return "Low"
