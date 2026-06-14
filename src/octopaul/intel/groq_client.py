"""Minimal Groq API client (OpenAI-compatible), stdlib only. Never log the key."""

import json
import os
import time
import urllib.error
import urllib.request

from octopaul.config import PROJECT_ROOT

API = "https://api.groq.com/openai/v1/chat/completions"

EXTRACT_MODEL = "llama-3.1-8b-instant"   # structurer
SCOUT_MODEL = "groq/compound-mini"       # server-side web search
CRITIC_MODEL = "llama-3.3-70b-versatile" # face-validity reviews


def _key() -> str:
    # .env is authoritative, checked before the ambient environment.
    env = PROJECT_ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("GROQ_API_KEY="):
                k = line.split("=", 1)[1].strip()
                if k:
                    return k
    k = os.environ.get("GROQ_API_KEY")
    if not k:
        raise RuntimeError("GROQ_API_KEY not found in .env or environment")
    return k


# Transient statuses worth retrying.
_RETRYABLE = {413, 429, 500, 502, 503, 529}


def chat(
    messages: list[dict],
    model: str = EXTRACT_MODEL,
    json_mode: bool = False,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    retries: int = 2,
) -> dict:
    body: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    data = json.dumps(body).encode()
    last: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            API,
            data=data,
            headers={
                "Authorization": f"Bearer {_key()}",
                "Content-Type": "application/json",
                "User-Agent": "octopaul/0.1",  # default UA gets 403'd
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            last = e
            if e.code in _RETRYABLE and attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    raise last  # unreachable; satisfies the type checker


def text_of(resp: dict) -> str:
    return resp["choices"][0]["message"]["content"]
