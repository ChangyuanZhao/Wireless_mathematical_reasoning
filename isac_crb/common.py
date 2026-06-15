"""
Shared config, types, LLM utilities for isac_crb.
"""

import re
import json
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Optional

try:
    from huggingface_hub import InferenceClient
except ImportError:
    InferenceClient = Any


# =============================================================================
# Config
# =============================================================================

DEFAULT_MODEL        = "Qwen/Qwen2.5-72B-Instruct"
MAX_TOKENS_PLAN      = 3072   # planner generates full operation list at once
MAX_TOKENS_PATCH     = 2048   # patcher fixes a subset of operations
MAX_TOKENS_STRATEGY  = 1024   # kept for analyzer compatibility
MAX_API_RETRIES      = 8
RETRY_BASE_DELAY     = 5.0
RETRY_MAX_DELAY      = 60.0

MODEL_ALIASES = {
    "qwen2.5-72b": "Qwen/Qwen2.5-72B-Instruct",
    "deepseek-r1": "deepseek-reasoner",
}

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_HF_COMPAT_MODELS = {
    "deepseek-ai/deepseek-r1": "deepseek-reasoner",
}
DEEPSEEK_API_MODELS = {
    "deepseek-reasoner",
    "deepseek-chat",
    "deepseek-v4-flash",
    "deepseek-v4-pro",
}


# =============================================================================
# Data types
# =============================================================================

@dataclass
class StepRecord:
    step:          int
    operation:     str
    store_as:      Optional[str]
    args:          dict
    justification: str
    result_str:    str
    passed:        bool
    error:         str  = ""
    warnings:      str  = ""


# =============================================================================
# LLM call
# =============================================================================

_RETRYABLE_STATUS_CODES = (429, 502, 503, 504)


def _extract_status_code(exc: Exception) -> Optional[int]:
    """Best-effort HTTP status extraction from huggingface_hub/httpx exceptions."""
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if isinstance(status_code, int):
        return status_code

    m = re.search(r"\b(429|502|503|504)\b", str(exc))
    if m:
        return int(m.group(1))
    return None


def _is_retryable_api_error(exc: Exception) -> tuple[bool, str]:
    status_code = _extract_status_code(exc)
    if status_code in _RETRYABLE_STATUS_CODES:
        return True, f"HTTP {status_code}"

    text = str(exc).lower()
    transient_markers = (
        "timeout",
        "timed out",
        "connection reset",
        "temporarily unavailable",
        "server error",
        "service unavailable",
        "gateway",
        "rate limit",
        "too many requests",
    )
    if any(marker in text for marker in transient_markers):
        return True, "transient transport/server error"

    return False, ""


def _compute_retry_wait(attempt: int) -> float:
    """Exponential backoff with jitter, capped at RETRY_MAX_DELAY seconds."""
    base_wait = min(RETRY_BASE_DELAY * (2 ** attempt), RETRY_MAX_DELAY)
    jitter = random.uniform(0.0, min(1.0, 0.2 * base_wait))
    return base_wait + jitter


def resolve_model_name(model: str) -> str:
    """
    Resolve short aliases to API model ids.
    Unknown values are returned unchanged so full ids still work.
    """
    raw = model.strip()
    alias_resolved = MODEL_ALIASES.get(raw, raw)
    return DEEPSEEK_HF_COMPAT_MODELS.get(alias_resolved.lower(), alias_resolved)


def model_provider(model: str) -> str:
    normalized = resolve_model_name(model).strip().lower()
    if normalized in DEEPSEEK_API_MODELS:
        return "deepseek"
    return "huggingface"


def token_env_var_for_model(model: str) -> str:
    return "DEEPSEEK_API_KEY" if model_provider(model) == "deepseek" else "HF_TOKEN"


class _DeepSeekChatCompletions:
    def __init__(self, api_key: str):
        self.api_key = api_key

    def create(self, *, model: str, messages: list[dict], max_tokens: int, temperature: float):
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{DEEPSEEK_BASE_URL}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            exc = RuntimeError(
                f"DeepSeek API HTTP {e.code}: {detail[:500]}"
            )
            setattr(exc, "response", SimpleNamespace(status_code=e.code))
            raise exc from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"DeepSeek API transport error: {e}") from e

        return _namespaceify(data)


class _DeepSeekChat:
    def __init__(self, api_key: str):
        self.completions = _DeepSeekChatCompletions(api_key)


class DeepSeekClient:
    def __init__(self, api_key: str):
        self.chat = _DeepSeekChat(api_key)


def _namespaceify(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _namespaceify(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_namespaceify(v) for v in value]
    return value


def create_llm_client(model: str, api_key: str):
    provider = model_provider(model)
    if provider == "deepseek":
        return DeepSeekClient(api_key)

    try:
        from huggingface_hub import InferenceClient as HFInferenceClient
    except ImportError as exc:
        raise ImportError("Run: pip install huggingface_hub") from exc
    return HFInferenceClient(api_key=api_key)

def call_llm(client: InferenceClient, messages: list[dict],
             model: str, max_tokens: int) -> tuple[str, dict]:
    """
    Returns (content, usage) where usage = {"prompt_tokens": int, "completion_tokens": int}.
    """
    for attempt in range(MAX_API_RETRIES):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.2,
            )
            msg     = response.choices[0].message
            content = msg.content or ""
            # DeepSeek-R1 style: reasoning in separate field, answer in content
            if not content and hasattr(msg, "reasoning_content"):
                content = msg.reasoning_content or ""
            usage = {}
            if hasattr(response, "usage") and response.usage:
                usage = {
                    "prompt_tokens":     response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                }
            return content, usage
        except Exception as e:
            retryable, reason = _is_retryable_api_error(e)
            if not retryable or attempt == MAX_API_RETRIES - 1:
                raise
            wait = _compute_retry_wait(attempt)
            print(
                f"  [API error: {e}] "
                f"Retryable ({reason}); retrying in {wait:.1f}s "
                f"(attempt {attempt + 1}/{MAX_API_RETRIES})..."
            )
            time.sleep(wait)


# =============================================================================
# Response cleanup
# =============================================================================

def strip_thinking(text: str) -> str:
    """
    Remove <think>...</think> blocks (DeepSeek-R1 style).
    For other models these tags don't appear, so this is a no-op.
    """
    import re as _re
    # Remove <think> blocks entirely — they contain scratchpad, not the answer
    text = _re.sub(r"<think>.*?</think>", "", text, flags=_re.DOTALL)
    return text.strip()


# =============================================================================
# JSON parsing
# =============================================================================

def _fix_json_escapes(s: str) -> str:
    valid = {'"', '\\', '/', 'b', 'f', 'n', 'r', 't'}
    result = []
    i = 0
    while i < len(s):
        if s[i] == '\\' and i + 1 < len(s):
            nxt = s[i + 1]
            if nxt in valid:
                result.append(s[i]); result.append(nxt); i += 2
            elif nxt == 'u' and i + 5 < len(s):
                result.append(s[i:i + 6]); i += 6
            else:
                result.append(nxt); i += 2
        else:
            result.append(s[i]); i += 1
    return ''.join(result)


def extract_json_object(text: str) -> Optional[dict]:
    """Extract first JSON object from text (handles markdown fences)."""
    text = re.sub(r"```(?:json)?\s*", "", text).replace("```", "").strip()
    s, e = text.find("{"), text.rfind("}")
    if s == -1 or e == -1:
        return None
    raw = text[s:e+1]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        try:
            return json.loads(_fix_json_escapes(raw))
        except json.JSONDecodeError:
            return None


def _try_parse_json(text: str):
    """Try to parse JSON object or array from text. Returns parsed value or None."""
    text = re.sub(r"```(?:json)?\s*", "", text).replace("```", "").strip()

    # Try object
    s, e = text.find("{"), text.rfind("}")
    if s != -1 and e != -1:
        raw = text[s:e+1]
        for candidate in (raw, _fix_json_escapes(raw)):
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

    # Try array
    s, e = text.find("["), text.rfind("]")
    if s != -1 and e != -1:
        raw = text[s:e+1]
        for candidate in (raw, _fix_json_escapes(raw)):
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

    return None
