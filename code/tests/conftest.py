import pytest

from agent import config
from agent.store import load_store


@pytest.fixture(scope="session")
def store():
    return load_store(config.DATASET_DIR)


@pytest.fixture
def llm_env(monkeypatch, tmp_path):
    """Fake keys for both providers, default routing, and a private cache directory."""
    from agent import config
    monkeypatch.setenv("GROQ_LLM_API_KEY", "test-key-groq")
    monkeypatch.setenv("MINISTRAL_LLM_API_KEY", "test-key-mistral")
    monkeypatch.setenv("GEMINI_LLM_API_KEY", "")
    for name in ("LLM_TEXT_PROVIDER", "LLM_TEXT_MODEL", "LLM_VISION_PROVIDER", "LLM_VISION_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    return tmp_path


def make_llm(llm_env, **clients):
    """An LLM over fake clients. Text and vision try the clients in the order given, as 'text-<name>' / 'vision-<name>'."""
    from agent.llm import LLM
    routes = {"text": [(n, f"text-{n}") for n in clients], "vision": [(n, f"vision-{n}") for n in clients]}
    return LLM(routes=routes, clients=clients, cache_path=llm_env / "cache" / "llm.sqlite",
               usage_path=llm_env / "cache" / "usage.jsonl")
