"""Shared helper functions for all RAG demos.

Handles:
1. Reading `.env` and creating the Groq client
2. Retrying automatically if Groq hits a rate limit
3. Caching responses in `.cache/` so re-runs don't waste quota
4. Printing token usage and latency
"""

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from groq import APIConnectionError, Groq, InternalServerError, RateLimitError

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / ".cache"

DEFAULT_FAST = "qwen/qwen3.8-27b"
DEFAULT_SMART = "openai/gpt-oss-120b"


@dataclass
class LLMResult:
    content: str
    model: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    cached: bool = False


def resolve_model(model="fast"):
    """Turn 'fast' or 'smart' into the model name from .env."""
    load_dotenv(REPO_ROOT / ".env")
    if model == "fast":
        return os.getenv("GROQ_MODEL_FAST", DEFAULT_FAST)
    if model == "smart":
        return os.getenv("GROQ_MODEL_SMART", DEFAULT_SMART)
    return model


def get_client():
    """Create a Groq client using GROQ_API_KEY from .env."""
    load_dotenv(REPO_ROOT / ".env")
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_key_here":
        raise RuntimeError("Missing GROQ_API_KEY. Copy .env.example to .env and add your key.")
    return Groq(api_key=api_key)


def chat_completion(
    messages,
    model="fast",
    temperature=0.2,
    top_p=1.0,
    max_tokens=512,
    response_format=None,
    use_cache=True,
    client=None,
    cache_dir=None,
):
    """Send messages to Groq with disk caching and simple retry backoff."""
    resolved_model = resolve_model(model)
    payload = {
        "model": resolved_model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    if response_format is not None:
        payload["response_format"] = response_format

    # Check disk cache first so repeated runs are instant and free
    raw = json.dumps(payload, sort_keys=True)
    key = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    cache_file = (cache_dir or CACHE_DIR) / f"{key}.json"

    if use_cache and cache_file.exists():
        saved = json.loads(cache_file.read_text(encoding="utf-8"))
        return LLMResult(**saved, latency_ms=0.0, cached=True)

    groq_client = client or get_client()

    # Retry up to 4 times with exponential backoff (1.5s, 3s, 6s, 12s)
    for attempt in range(5):
        try:
            start = time.perf_counter()
            resp = groq_client.chat.completions.create(**payload)
            elapsed_ms = round((time.perf_counter() - start) * 1000, 1)

            result = LLMResult(
                content=resp.choices[0].message.content or "",
                model=resp.model or resolved_model,
                finish_reason=resp.choices[0].finish_reason or "unknown",
                prompt_tokens=resp.usage.prompt_tokens,
                completion_tokens=resp.usage.completion_tokens,
                total_tokens=resp.usage.total_tokens,
                latency_ms=elapsed_ms,
                cached=False,
            )

            if use_cache:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                data = {
                    "content": result.content,
                    "model": result.model,
                    "finish_reason": result.finish_reason,
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "total_tokens": result.total_tokens,
                }
                cache_file.write_text(json.dumps(data, indent=2), encoding="utf-8")

            return result
        except (RateLimitError, APIConnectionError, InternalServerError) as err:
            if attempt == 4:
                raise
            wait = 1.5 * (2**attempt)
            print(f"[retry {attempt + 1}/4] {type(err).__name__} — waiting {wait:.1f}s...")
            time.sleep(wait)


def print_usage(result, label=""):
    tag = f"[{label}] " if label else ""
    speed = "CACHE" if result.cached else f"{result.latency_ms:.0f}ms"
    print(
        f"{tag}tokens: prompt={result.prompt_tokens}, completion={result.completion_tokens}, "
        f"total={result.total_tokens} | finish={result.finish_reason} | {speed}"
    )


def print_total_usage(results):
    if not results:
        return
    p = sum(r.prompt_tokens for r in results)
    c = sum(r.completion_tokens for r in results)
    t = sum(r.total_tokens for r in results)
    hits = sum(1 for r in results if r.cached)
    print(f"\nTotal across {len(results)} run(s) ({hits} cached): prompt={p}, completion={c}, total={t} tokens")
