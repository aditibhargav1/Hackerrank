"""Configuration, paths, environment loading, and model pricing."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
EVAL_DIR = CODE_DIR / "evaluation"
TRACES_DIR = EVAL_DIR / "traces"
CACHE_DIR = EVAL_DIR / "cache"
DEFAULT_OUTPUT_CSV = REPO_ROOT / "output.csv"

# Load .env without overriding explicit shell environment variables
load_dotenv(REPO_ROOT / ".env", override=False)
load_dotenv(CODE_DIR / ".env", override=False)

# Pricing per 1,000,000 tokens in USD (authoritative paid-tier list rates; estimates only if free-tier)
MODEL_PRICING_USD_PER_M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.075, 0.30),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "offline-deterministic": (0.0, 0.0),
}


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    model: str
    api_key: str | None


def get_llm_config(provider_override: str | None = None, model_override: str | None = None) -> LLMConfig:
    """Resolve LLM provider, model, and API key from environment variables."""
    provider = (provider_override or os.environ.get("LLM_PROVIDER") or "").strip().lower()

    gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY")

    if not provider:
        if gemini_key:
            provider = "gemini"
        elif openai_key:
            provider = "openai"
        else:
            provider = "offline"

    if provider == "gemini":
        model = model_override or os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash-lite"
        return LLMConfig(provider="gemini", model=model, api_key=gemini_key)
    if provider == "openai":
        model = model_override or os.environ.get("OPENAI_MODEL") or "gpt-4o-mini"
        return LLMConfig(provider="openai", model=model, api_key=openai_key)
    return LLMConfig(provider="offline", model="offline-deterministic", api_key=None)


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a model call from input and output token counts."""
    in_rate, out_rate = MODEL_PRICING_USD_PER_M.get(model, (0.15, 0.60))
    return (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0
