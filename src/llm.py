"""One function to call the LLM: ask_json(prompt, schema) -> validated pydantic object.

Free backends, switched with LLM_BACKEND in .env:
    LLM_BACKEND=gemini   (default) Gemini Flash-Lite, free tier, needs GEMINI_API_KEY
    LLM_BACKEND=ollama   local model through Ollama, e.g. qwen2.5:7b, no key, offline

.env example (in the repo root, never commit it):
    GEMINI_API_KEY=your-key-from-aistudio.google.com
    LLM_BACKEND=gemini
    GEMINI_MODEL=gemini-3.5-flash-lite
    OLLAMA_MODEL=qwen2.5:7b

Every answer is cached in data/llm_cache/ (keyed by backend + model + prompt),
so re-running a script never spends the free daily quota twice.
"""
import hashlib
import json
import os
import re
import time

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

load_dotenv()

BACKEND = os.getenv("LLM_BACKEND", "gemini").lower()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_CTX = int(os.getenv("OLLAMA_CTX", "32768"))      # Ollama's default context is too small
CACHE_DIR = os.getenv("LLM_CACHE_DIR", os.path.join(os.path.dirname(__file__), "..", "data", "llm_cache"))

# Free tier for Flash-Lite is ~15 requests/minute; stay a little under it.
MIN_SECONDS_BETWEEN_CALLS = float(os.getenv("MIN_SECONDS_BETWEEN_CALLS", "4.5"))
MAX_RETRIES = 6

_last_call = 0.0
_gemini_client = None

STATS = {"calls": 0, "cached": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0}


def model_name():
    return GEMINI_MODEL if BACKEND == "gemini" else OLLAMA_MODEL


def _cache_path(prompt, schema):
    key = json.dumps([BACKEND, model_name(), schema.__name__, prompt])
    return os.path.join(CACHE_DIR, hashlib.sha256(key.encode()).hexdigest() + ".json")


def _throttle():
    global _last_call
    wait = MIN_SECONDS_BETWEEN_CALLS - (time.time() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.time()


def _gemini(prompt, schema):
    global _gemini_client
    from google import genai
    from google.genai import errors, types

    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    config = types.GenerateContentConfig(
        temperature=0,
        response_mime_type="application/json",
        response_schema=schema,
    )
    for attempt in range(MAX_RETRIES):
        _throttle()
        try:
            resp = _gemini_client.models.generate_content(
                model=GEMINI_MODEL, contents=prompt, config=config)
            usage = resp.usage_metadata
            STATS["input_tokens"] += (usage.prompt_token_count or 0) if usage else 0
            STATS["output_tokens"] += (usage.candidates_token_count or 0) if usage else 0
            if resp.parsed is not None:
                return resp.parsed
            return schema.model_validate_json(resp.text)       # fallback parse
        except errors.APIError as e:
            if e.code == 429:
                msg = str(e)
                if "PerDay" in msg or "per day" in msg.lower():
                    raise RuntimeError("Gemini daily free quota used up; it resets at midnight Pacific. "
                                       "Cached answers are kept, so just re-run tomorrow.") from e
                m = re.search(r"retry in ([\d.]+)s", msg) or re.search(r"'retryDelay': '(\d+)s'", msg)
                delay = float(m.group(1)) + 1 if m else 20 * (attempt + 1)
                print(f"  rate limited, waiting {delay:.0f}s", flush=True)
                time.sleep(delay)
            elif e.code in (500, 502, 503, 504):
                time.sleep(10 * (attempt + 1))
            else:
                raise
        except ValidationError:
            if attempt == MAX_RETRIES - 1:
                raise
    raise RuntimeError("Gemini call failed after retries")


def _ollama(prompt, schema):
    import ollama
    for attempt in range(3):
        resp = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format=schema.model_json_schema(),
            options={"temperature": 0, "num_ctx": OLLAMA_CTX},
        )
        STATS["input_tokens"] += resp.get("prompt_eval_count") or 0
        STATS["output_tokens"] += resp.get("eval_count") or 0
        try:
            return schema.model_validate_json(resp["message"]["content"])
        except ValidationError:
            if attempt == 2:
                raise


def ask_json(prompt, schema: type[BaseModel], use_cache=True):
    """Send `prompt`, get back an instance of `schema` (a pydantic model)."""
    path = _cache_path(prompt, schema)
    if use_cache and os.path.exists(path):
        STATS["cached"] += 1
        with open(path) as f:
            return schema.model_validate_json(f.read())

    t0 = time.time()
    out = _gemini(prompt, schema) if BACKEND == "gemini" else _ollama(prompt, schema)
    STATS["calls"] += 1
    STATS["seconds"] += time.time() - t0

    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(path, "w") as f:
        f.write(out.model_dump_json())
    return out


if __name__ == "__main__":
    # Step 3 "done when": python src/llm.py  -> prints a parsed answer
    class Ping(BaseModel):
        answer: str

    print(BACKEND, model_name())
    print(ask_json('Reply with JSON {"answer": "..."} saying hello in 3 words.', Ping, use_cache=False))
