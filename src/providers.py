#!/usr/bin/env python3
"""Provider registry for the cross-model CRFE matrix.

Four DISTINCT model families, each at an efficient tier (avoid overspend):
  OpenAI    -> gpt-5.4-mini
  Anthropic -> claude-haiku-4-5
  Google    -> gemini-3.5-flash
  Alibaba   -> qwen-flash

Endpoint URLs and API keys come only from local untracked config files
(c3mas/.env and c3mas/.providers.env; see the *.example files at repo root).
"""
import os

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def _load(path):
    env = {}
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line and "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1); env[k.strip()] = v.strip()
    return env

_E = _load(os.path.join(BASE, "c3mas", ".env"))
_P = _load(os.path.join(BASE, "c3mas", ".providers.env"))

# family -> dict(base_url, api_key, model)
PROVIDERS = {
    "OpenAI": dict(base_url=_E.get("C3MAS_BASE_URL"),
                   api_key=_E.get("C3MAS_API_KEY"), model="gpt-5.4-mini"),
    "Anthropic": dict(base_url=_P.get("CLAUDE_BASE_URL"),
                      api_key=_P.get("CLAUDE_API_KEY"), model="claude-haiku-4-5"),
    "Google": dict(base_url=_P.get("GEMINI_BASE_URL"),
                   api_key=_P.get("GEMINI_API_KEY"), model="gemini-3.5-flash"),
    "Alibaba": dict(base_url=_P.get("QWEN_BASE_URL"),
                    api_key=_P.get("QWEN_API_KEY"), model="qwen-flash"),
}
FAMILIES = ["OpenAI", "Anthropic", "Google", "Alibaba"]

def kw(family):
    """kwargs for llm_client.chat/chat_json to hit this family."""
    p = PROVIDERS[family]
    return dict(base_url=p["base_url"], api_key=p["api_key"], model=p["model"])
