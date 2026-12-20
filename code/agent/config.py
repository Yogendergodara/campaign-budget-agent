"""Filesystem locations and LLM settings (environment variables, optionally from code/.env)."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
TRACES_DIR = CODE_DIR / "traces"
CACHE_DIR = CODE_DIR / "cache"
OUTPUT_CSV = REPO_ROOT / "output.csv"
DEBUG_OUTPUT_CSV = CACHE_DIR / "sample_output.csv"

load_dotenv(CODE_DIR / ".env")

LLM_WORKERS = int(os.environ.get("LLM_WORKERS", "2"))
# USD per 1M tokens. 0.0 on the free tier.
LLM_PRICE_IN_PER_M = float(os.environ.get("LLM_PRICE_IN_PER_M", "0.0"))
LLM_PRICE_OUT_PER_M = float(os.environ.get("LLM_PRICE_OUT_PER_M", "0.0"))

# provider name -> (OpenAI-compatible base url, prefix of its key variable)
_PROVIDERS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ"),
    "mistral": ("https://api.mistral.ai/v1", "MINISTRAL"),
}
# Which text role writes the narrative for a question family. Everything else uses the "text" role.
FAMILY_ROLE = {"ALLOCATE": "text_light", "CAPACITY": "text_light"}
# Tried after the configured route, in this order, when it is rate limited or unusable
_FALLBACKS = {"text": [("groq", "openai/gpt-oss-120b"), ("groq", "openai/gpt-oss-20b"), ("mistral", "mistral-small-latest")],
              "vision": [("mistral", "mistral-small-latest")]}


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    api_key: str  # never logged, cached or traced


def provider(name: str) -> Provider:
    base_url, prefix = _PROVIDERS[name]
    return Provider(name, base_url, os.environ.get(f"{prefix}_LLM_API_KEY", ""))


def providers_with_a_key() -> list[str]:
    return [name for name in _PROVIDERS if provider(name).api_key]


def routes() -> dict[str, list[tuple[str, str]]]:
    """(provider, model) pairs that answer each role, best first. A provider without a key is left out.

    The route is LLM_TEXT_PROVIDER / LLM_TEXT_MODEL (default Groq) and LLM_VISION_PROVIDER / LLM_VISION_MODEL
    (default Mistral), followed by the fallbacks in _FALLBACKS. The text_light role (FAMILY_ROLE) is the text provider
    with LLM_TEXT_LIGHT_MODEL (default openai/gpt-oss-20b).
    """
    env = os.environ.get
    chosen = {"text": (env("LLM_TEXT_PROVIDER", "groq"), env("LLM_TEXT_MODEL", "openai/gpt-oss-120b")),
              "vision": (env("LLM_VISION_PROVIDER", "mistral"), env("LLM_VISION_MODEL", "mistral-small-latest"))}
    for name, _ in list(chosen.values()):
        if name not in _PROVIDERS:
            raise ValueError(f"unknown LLM provider {name!r}, expected one of {sorted(_PROVIDERS)}")
    # the light role: the text provider with a smaller model, which has its own quota, and no other fallback
    chosen["text_light"] = (chosen["text"][0], env("LLM_TEXT_LIGHT_MODEL", "openai/gpt-oss-20b"))
    return {role: [r for r in dict.fromkeys([chosen[role], *_FALLBACKS.get(role, [])]) if provider(r[0]).api_key]
            for role in chosen}
