"""Minimal Groq API client (OpenAI-compatible), stdlib only.

Key from GROQ_API_KEY env var, falling back to the repo .env (untracked).
Used by intel.officer. Never log or print the key.
"""

import json
import os
import time
import urllib.error
import urllib.request

from octopaul.config import PROJECT_ROOT

API = "https://api.groq.com/openai/v1/chat/completions"

EXTRACT_MODEL = "llama-3.1-8b-instant"   # fast structurer
SCOUT_MODEL = "groq/compound-mini"       # server-side web search, single tool call
CRITIC_MODEL = "llama-3.3-70b-versatile" # post-run face-validity reviews


def _key() -> str:
    # The project .env is authoritative, checked BEFORE the ambient environment.
    # A stale GROQ_API_KEY exported in the user's shell once overrode the valid
    # .env key and 401'd the server while the CLI (clean env) worked — confusing
    # and exactly the kind of silent breakage no-bullshit forbids. The committed
    # .env is the single source of truth for this project's keys.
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


# Transient Groq statuses worth retrying. 413 shows up on the compound models
# when their server-side web search pulls in too much context on a given run —
# it is non-deterministic, so a retry often succeeds with a lighter search.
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
                "User-Agent": "octopaul/0.1",  # Groq edge 403s the default UA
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
    raise last  # unreachable, but keeps the type checker honest


def text_of(resp: dict) -> str:
    return resp["choices"][0]["message"]["content"]
