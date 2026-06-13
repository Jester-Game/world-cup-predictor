"""Minimal Groq API client (OpenAI-compatible), stdlib only.

Key from GROQ_API_KEY env var, falling back to the repo .env (untracked).
Used by intel.officer. Never log or print the key.
"""

import json
import os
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


def chat(
    messages: list[dict],
    model: str = EXTRACT_MODEL,
    json_mode: bool = False,
    temperature: float = 0.2,
    max_tokens: int = 2048,
) -> dict:
    body: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(
        API,
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {_key()}",
            "Content-Type": "application/json",
            # Groq's edge 403s the default Python-urllib user agent
            "User-Agent": "octopaul/0.1",
        },
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def text_of(resp: dict) -> str:
    return resp["choices"][0]["message"]["content"]
