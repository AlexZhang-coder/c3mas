#!/usr/bin/env python3
"""Unified LLM client for C3-MAS.

- OpenAI-compatible chat completions (works with the relay's base_url).
- Structured JSON output with schema-shaped prompting + parse/repair.
- Up to MAX_RETRIES retries with backoff.
- Empty-data circuit breaker (raises on empty/blank content).
- Logs EVERY call's returned model id + usage to a JSONL provenance log,
  so the paper can state exactly which models were actually hit.

Reads base_url / key from c3mas/.env (KEY=VALUE lines).
"""
import os, json, time, urllib.request, urllib.error, re, hashlib

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENV_PATH = os.path.join(BASE, "c3mas", ".env")
LOG_DIR = os.path.join(BASE, "c3mas", "results", "provenance")
MAX_RETRIES = 2

def _load_env():
    env = {}
    if os.path.exists(ENV_PATH):
        for line in open(ENV_PATH):
            line = line.strip()
            if line and "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1); env[k.strip()] = v.strip()
    return env

_ENV = _load_env()

class EmptyDataError(Exception):
    pass

def _provenance(record):
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, "llm_calls.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

def chat(messages, model=None, temperature=0.2, max_tokens=2048,
         base_url=None, api_key=None, tag="", response_json=True):
    """Single chat call. Returns dict: {content, model_returned, usage}."""
    base_url = base_url or _ENV.get("C3MAS_BASE_URL")
    api_key  = api_key  or _ENV.get("C3MAS_API_KEY")
    model    = model    or _ENV.get("C3MAS_MODEL", "gpt-5.4-mini")
    b = base_url.rstrip("/")
    # if base_url already ends in /v1 (or /compatible-mode/v1), don't add /v1 again
    if b.endswith("/v1") or b.endswith("/compatible-mode/v1"):
        url = b + "/chat/completions"
    else:
        url = b + "/v1/chat/completions"
    payload = {"model": model, "messages": messages, "temperature": temperature,
               "max_tokens": max_tokens}
    if response_json:
        payload["response_format"] = {"type": "json_object"}
    data = json.dumps(payload).encode("utf-8")
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            req = urllib.request.Request(url, data=data, headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "curl/8.5.0",
                "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=28) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            content = obj["choices"][0]["message"]["content"]
            model_ret = obj.get("model", model)
            usage = obj.get("usage", {})
            if content is None or not str(content).strip():
                raise EmptyDataError("blank content")
            _provenance(dict(ts=time.time(), tag=tag, model_req=model,
                             model_returned=model_ret, usage=usage,
                             attempt=attempt, temp=temperature))
            return dict(content=content, model_returned=model_ret, usage=usage)
        except (urllib.error.HTTPError, urllib.error.URLError, EmptyDataError,
                KeyError, json.JSONDecodeError) as e:
            last_err = e
            detail = ""
            if isinstance(e, urllib.error.HTTPError):
                try: detail = e.read().decode("utf-8")[:300]
                except Exception: pass
            _provenance(dict(ts=time.time(), tag=tag, model_req=model,
                             error=str(e), detail=detail, attempt=attempt))
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"LLM call failed after {MAX_RETRIES} retries [{tag}]: {last_err}")

def _extract_json(text):
    """Robust JSON extraction: direct parse, then fenced, then first {...}."""
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if m:
        try: return json.loads(m.group(1).strip())
        except Exception: pass
    m = re.search(r"(\{.*\})", text, re.DOTALL)
    if m:
        try: return json.loads(m.group(1))
        except Exception: pass
    return None

def chat_json(messages, schema_hint=None, tag="", **kw):
    """Chat that must return a JSON object. Repairs once if needed.
    Returns (obj_dict, model_returned). Raises if unparseable after retries."""
    res = chat(messages, tag=tag, response_json=True, **kw)
    obj = _extract_json(res["content"])
    if obj is not None:
        return obj, res["model_returned"]
    # one repair attempt: ask model to fix into valid JSON
    repair = messages + [
        {"role": "assistant", "content": res["content"]},
        {"role": "user", "content": "Your previous reply was not valid JSON. "
         "Return ONLY a single valid JSON object, no prose, no code fences." +
         (f" Follow this shape: {schema_hint}" if schema_hint else "")}]
    res2 = chat(repair, tag=tag + ":repair", response_json=True, **kw)
    obj = _extract_json(res2["content"])
    if obj is None:
        raise EmptyDataError(f"unparseable JSON after repair [{tag}]")
    return obj, res2["model_returned"]

if __name__ == "__main__":
    prompt = "Return a JSON object with keys hello (value world) and n (value 3)."
    obj, mdl = chat_json([{"role": "user", "content": prompt}], tag="smoketest")
    print("parsed:", obj, "| model:", mdl)
