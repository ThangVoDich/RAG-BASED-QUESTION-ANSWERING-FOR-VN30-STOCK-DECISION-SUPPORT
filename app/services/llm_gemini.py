# app/services/llm_gemini.py
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Dict, Optional, Protocol, Set

# Auto-load .env
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# =========================
# Optional SDK imports
# =========================
try:
    from google import genai  # pip install google-genai
except Exception:
    genai = None

try:
    from openai import OpenAI  # pip install openai
except Exception:
    OpenAI = None

try:
    import anthropic  # pip install anthropic
except Exception:
    anthropic = None

try:
    import cohere  # pip install cohere
except Exception:
    cohere = None

try:
    from mistralai import Mistral  # pip install mistralai
except Exception:
    Mistral = None

try:
    from groq import Groq  # pip install groq
except Exception:
    Groq = None


# =========================
# Shared types + settings
# =========================
class LLMClient(Protocol):
    def generate(self, prompt: str, model: Optional[str] = None) -> str: ...


SUPPORTED_LLM_PROVIDERS: Set[str] = {
    "gemini",
    "openai",
    "claude",
    "anthropic",  # alias
    "cohere",
    "mistral",
    "groq",
    "cerebras",
}


@dataclass
class LLMSettings:
    provider: str
    temperature: float
    max_tokens: int


def get_llm_settings() -> LLMSettings:
    return LLMSettings(
        provider=(os.getenv("LLM_PROVIDER", "gemini") or "gemini").strip().lower(),
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
        max_tokens=int(os.getenv("LLM_MAX_TOKENS", "1024")),
    )


# =========================
# GEMINI
# =========================
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


class GeminiLLM:
    """
    Env:
      - GEMINI_API_KEY (recommended) or GOOGLE_API_KEY
      - GEMINI_MODEL (optional)
    """

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        if genai is None:
            raise RuntimeError("Missing dependency 'google-genai'. Install: pip install google-genai")

        self.model = model or DEFAULT_GEMINI_MODEL
        api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

        if api_key:
            self.client = genai.Client(api_key=api_key)
        else:
            self.client = genai.Client()  # ADC if available

    def generate(
        self,
        prompt: str,
        model: Optional[str] = None,
        max_retries: int = 3,
        retry_sleep: float = 1.5,
    ) -> str:
        prompt = (prompt or "").strip()
        if not prompt:
            return ""

        use_model = model or self.model
        last_err: Optional[Exception] = None

        for attempt in range(1, max_retries + 1):
            try:
                resp = self.client.models.generate_content(model=use_model, contents=prompt)
                return (getattr(resp, "text", "") or "").strip()
            except Exception as e:
                last_err = e
                if attempt < max_retries:
                    time.sleep(retry_sleep * attempt)
                    continue
                break

        raise RuntimeError(f"Gemini generate failed after {max_retries} retries: {last_err}")


# Backward-compatible singleton for Gemini-only calls
_GEMINI_CLIENT: Optional[GeminiLLM] = None


def get_gemini_client() -> GeminiLLM:
    global _GEMINI_CLIENT
    if _GEMINI_CLIENT is not None:
        return _GEMINI_CLIENT
    _GEMINI_CLIENT = GeminiLLM()
    return _GEMINI_CLIENT


def gemini_text(prompt: str, model: Optional[str] = None) -> str:
    """Always uses Gemini (for old code)."""
    return get_gemini_client().generate(prompt=prompt, model=model)


# =========================
# Other providers
# =========================
class OpenAILLM:
    def __init__(self, api_key: Optional[str], model: Optional[str], temperature: float = 0.2, max_tokens: int = 1024, base_url: Optional[str] = None):
        if OpenAI is None:
            raise RuntimeError("Missing dependency 'openai'. Install: pip install openai")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is missing.")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, prompt: str, model: Optional[str] = None) -> str:
        prompt = (prompt or "").strip()
        if not prompt:
            return ""
        resp = self.client.chat.completions.create(
            model=model or self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()


class ClaudeLLM:
    def __init__(self, api_key: Optional[str], model: Optional[str], temperature: float = 0.2, max_tokens: int = 1024):
        if anthropic is None:
            raise RuntimeError("Missing dependency 'anthropic'. Install: pip install anthropic")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is missing.")
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model or os.getenv("CLAUDE_MODEL", "claude-3-5-haiku-latest")
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, prompt: str, model: Optional[str] = None) -> str:
        prompt = (prompt or "").strip()
        if not prompt:
            return ""
        msg = self.client.messages.create(
            model=model or self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        parts = []
        for b in getattr(msg, "content", []) or []:
            t = getattr(b, "text", None)
            if t:
                parts.append(t)
        return "\n".join(parts).strip()


class CohereLLM:
    def __init__(self, api_key: Optional[str], model: Optional[str], temperature: float = 0.2, max_tokens: int = 1024):
        if cohere is None:
            raise RuntimeError("Missing dependency 'cohere'. Install: pip install cohere")
        if not api_key:
            raise RuntimeError("COHERE_API_KEY is missing.")
        self.client = cohere.Client(api_key)
        self.model = model or os.getenv("COHERE_MODEL", "command-r-plus")
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, prompt: str, model: Optional[str] = None) -> str:
        prompt = (prompt or "").strip()
        if not prompt:
            return ""
        resp = self.client.chat(model=model or self.model, message=prompt, temperature=self.temperature, max_tokens=self.max_tokens)
        return (getattr(resp, "text", "") or "").strip()


class MistralLLM:
    def __init__(self, api_key: Optional[str], model: Optional[str], temperature: float = 0.2, max_tokens: int = 1024):
        if Mistral is None:
            raise RuntimeError("Missing dependency 'mistralai'. Install: pip install mistralai")
        if not api_key:
            raise RuntimeError("MISTRAL_API_KEY is missing.")
        self.client = Mistral(api_key=api_key)
        self.model = model or os.getenv("MISTRAL_MODEL", "mistral-large-latest")
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, prompt: str, model: Optional[str] = None) -> str:
        prompt = (prompt or "").strip()
        if not prompt:
            return ""
        resp = self.client.chat.complete(
            model=model or self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()


class GroqLLM:
    def __init__(self, api_key: Optional[str], model: Optional[str], temperature: float = 0.2, max_tokens: int = 1024):
        if Groq is None:
            raise RuntimeError("Missing dependency 'groq'. Install: pip install groq")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is missing.")
        self.client = Groq(api_key=api_key)
        self.model = model or os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile")
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, prompt: str, model: Optional[str] = None) -> str:
        prompt = (prompt or "").strip()
        if not prompt:
            return ""
        resp = self.client.chat.completions.create(
            model=model or self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()


class CerebrasLLM:
    """OpenAI-compatible endpoint.
    Env: CEREBRAS_API_KEY, CEREBRAS_MODEL, CEREBRAS_BASE_URL(optional)
    """

    def __init__(self, api_key: Optional[str], model: Optional[str], temperature: float = 0.2, max_tokens: int = 1024):
        if OpenAI is None:
            raise RuntimeError("Missing dependency 'openai'. Install: pip install openai")
        if not api_key:
            raise RuntimeError("CEREBRAS_API_KEY is missing.")
        base_url = os.getenv("CEREBRAS_BASE_URL", "https://api.cerebras.ai/v1")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model or os.getenv("CEREBRAS_MODEL", "llama3.1-70b")
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, prompt: str, model: Optional[str] = None) -> str:
        prompt = (prompt or "").strip()
        if not prompt:
            return ""
        resp = self.client.chat.completions.create(
            model=model or self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()


# =========================
# Factories
# =========================
_ENV_CLIENT: Optional[LLMClient] = None
_PROVIDER_CLIENTS: Dict[str, LLMClient] = {}


def _normalize_provider(provider: Optional[str]) -> str:
    s = get_llm_settings()
    p = (provider or s.provider or "gemini").strip().lower()
    if p == "anthropic":
        p = "claude"
    return p


def get_llm_client(force_refresh: bool = False) -> LLMClient:
    """Singleton client chosen by env (LLM_PROVIDER)."""
    global _ENV_CLIENT
    if _ENV_CLIENT is not None and not force_refresh:
        return _ENV_CLIENT
    s = get_llm_settings()
    _ENV_CLIENT = get_llm_client_by_provider(s.provider, force_refresh=True)
    return _ENV_CLIENT


def get_llm_client_by_provider(provider: Optional[str] = None, force_refresh: bool = False) -> LLMClient:
    """Client per provider (cached), for user-selected LLM per request."""
    p = _normalize_provider(provider)
    if p not in SUPPORTED_LLM_PROVIDERS:
        raise ValueError(f"Unsupported provider '{p}'. Supported: {sorted(SUPPORTED_LLM_PROVIDERS)}")

    if not force_refresh and p in _PROVIDER_CLIENTS:
        return _PROVIDER_CLIENTS[p]

    s = get_llm_settings()

    if p == "gemini":
        cli: LLMClient = GeminiLLM(api_key=os.getenv("GEMINI_API_KEY"), model=os.getenv("GEMINI_MODEL"))
    elif p == "openai":
        cli = OpenAILLM(os.getenv("OPENAI_API_KEY"), os.getenv("OPENAI_MODEL"), s.temperature, s.max_tokens)
    elif p == "claude":
        cli = ClaudeLLM(os.getenv("ANTHROPIC_API_KEY"), os.getenv("CLAUDE_MODEL"), s.temperature, s.max_tokens)
    elif p == "cohere":
        cli = CohereLLM(os.getenv("COHERE_API_KEY"), os.getenv("COHERE_MODEL"), s.temperature, s.max_tokens)
    elif p == "mistral":
        cli = MistralLLM(os.getenv("MISTRAL_API_KEY"), os.getenv("MISTRAL_MODEL"), s.temperature, s.max_tokens)
    elif p == "groq":
        cli = GroqLLM(os.getenv("GROQ_API_KEY"), os.getenv("GROQ_MODEL"), s.temperature, s.max_tokens)
    elif p == "cerebras":
        cli = CerebrasLLM(os.getenv("CEREBRAS_API_KEY"), os.getenv("CEREBRAS_MODEL"), s.temperature, s.max_tokens)
    else:
        raise ValueError(f"Unsupported provider: {p}")

    _PROVIDER_CLIENTS[p] = cli
    return cli


def llm_text(prompt: str, provider: Optional[str] = None, model: Optional[str] = None) -> str:
    """One-shot generation:
    - provider None => uses env LLM_PROVIDER
    - provider set  => uses that provider (user choice)
    """
    client = get_llm_client_by_provider(provider) if provider else get_llm_client()
    return client.generate(prompt=prompt, model=model)


if __name__ == "__main__":
    print(llm_text("Viết 1 câu giải thích VN30 là gì."))