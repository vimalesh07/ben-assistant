from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class BenConfig:
    stt_model: str = "base"
    stt_device: str = "auto"
    stt_compute_type: str = "int8"
    language: str = "en"
    energy_threshold: float = 0.0018
    silence_seconds: float = 1.5
    follow_up_seconds: float = 5.0
    wake_word_required: bool = False
    response_style: str = "minimal"
    active_profile: str = "default"
    ollama_model: str = "llama3.2"
    ollama_timeout_seconds: float = 45.0
    ollama_warmup: bool = False
    news_provider: str = "rss"
    news_cache_seconds: float = 300.0
    research_cache_seconds: float = 300.0
    timezone: str = "Asia/Kolkata"
    latency_diagnostics: bool = False

    @classmethod
    def from_env(cls) -> "BenConfig":
        return cls(
            stt_model=os.getenv("BEN_STT_MODEL", "base"),
            stt_device=os.getenv("BEN_STT_DEVICE", "auto"),
            stt_compute_type=os.getenv("BEN_STT_COMPUTE_TYPE", "int8"),
            language=os.getenv("BEN_STT_LANGUAGE", "en"),
            energy_threshold=float(os.getenv("BEN_VAD_THRESHOLD", "0.0018")),
            silence_seconds=float(os.getenv("BEN_SILENCE_SECONDS", "1.5")),
            follow_up_seconds=float(os.getenv("BEN_FOLLOW_UP_SECONDS", "5")),
            wake_word_required=_bool_env("BEN_WAKE_WORD_REQUIRED"),
            response_style=os.getenv("BEN_RESPONSE_STYLE", "minimal"),
            active_profile=os.getenv("BEN_ACTIVE_PROFILE", "default"),
            ollama_model=os.getenv("BEN_OLLAMA_MODEL", "llama3.2"),
            ollama_timeout_seconds=float(os.getenv("BEN_OLLAMA_TIMEOUT", "45")),
            ollama_warmup=_bool_env("BEN_OLLAMA_WARMUP"),
            news_provider=os.getenv("BEN_NEWS_PROVIDER", "rss"),
            news_cache_seconds=float(os.getenv("BEN_NEWS_CACHE_SECONDS", "300")),
            research_cache_seconds=float(os.getenv("BEN_RESEARCH_CACHE_SECONDS", "300")),
            timezone=os.getenv("BEN_TIMEZONE", "Asia/Kolkata"),
            latency_diagnostics=_bool_env("BEN_LATENCY_DIAGNOSTICS"),
        )


def _bool_env(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}
