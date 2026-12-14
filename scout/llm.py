"""LLM access: provider-agnostic model factory, structured output with retry + fallback model."""
import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

load_dotenv()


class LLMError(RuntimeError):
    pass


def _get_secret(key: str) -> str | None:
    val = os.getenv(key)
    if val:
        return val
    try:
        import streamlit as st
        if key in st.secrets and isinstance(st.secrets[key], str):
            return st.secrets[key].strip() or None
        for _, section in st.secrets.items():
            if hasattr(section, "get") and isinstance(section.get(key), str):
                return section[key].strip() or None
    except Exception:
        pass
    return None


def _init_model(name):
    max_tokens = int(_get_secret("SCOUT_MAX_TOKENS") or "2048")
    if name.startswith(("google_genai:", "anthropic:")):
        if name.startswith("google_genai:"):
            return init_chat_model(name, max_output_tokens=max_tokens)
        return init_chat_model(name, max_tokens=max_tokens)
    or_key = _get_secret("OPENROUTER_API_KEY")
    oa_key = _get_secret("OPENAI_API_KEY")
    if or_key and ("/" in name or not oa_key):
        return init_chat_model(
            name,
            api_key=or_key,
            base_url="https://openrouter.ai/api/v1",
            max_tokens=max_tokens,
        )
    if oa_key:
        return init_chat_model(name, api_key=oa_key, max_tokens=max_tokens)
    raise LLMError("Set OPENROUTER_API_KEY (or provider API key) in .env or Streamlit Secrets.")


@lru_cache
def primary():
    return _init_model(_get_secret("SCOUT_MODEL") or "openai:openai/gpt-4o-mini")


@lru_cache
def fallback():
    name = _get_secret("SCOUT_FALLBACK_MODEL")
    return _init_model(name) if name else None


def structured_call(schema, messages, attempts: int = 2):
    """Pydantic-structured output. Retries the primary model with the validation error fed back,
    then tries the fallback model. Provider/credit errors jump straight to fallback. Raises LLMError if all fail."""
    fb = fallback()
    models = [primary()] * attempts + ([fb] if fb else [])
    msgs, last = list(messages), None
    idx = 0
    while idx < len(models):
        model = models[idx]
        try:
            out = model.with_structured_output(schema).invoke(msgs)
            return schema.model_validate(out) if isinstance(out, dict) else out
        except Exception as e:  # malformed output, provider error, timeout...
            last = f"[{getattr(model, 'model', None) or getattr(model, 'model_name', type(model).__name__)}] {e}"
            err_s = str(e).lower()
            if fb is not None and model is not fb and any(k in err_s for k in ("402", "429", "502", "503", "timeout")):
                idx = attempts  # jump straight to fallback on provider/credit/rate errors
                msgs = list(messages)
                continue
            msgs = list(messages) + [HumanMessage(
                f"Your previous output was invalid ({type(e).__name__}: {str(e)[:300]}). "
                "Return output that matches the schema exactly.")]
            idx += 1
    raise LLMError(f"Structured call for {schema.__name__} failed: {last}")


class _ToolModelWithFallback:
    def __init__(self, primary_bound, fallback_bound):
        self._primary = primary_bound
        self._fallback = fallback_bound

    def invoke(self, msgs):
        try:
            return self._primary.invoke(msgs)
        except Exception:
            if self._fallback is None:
                raise
            return self._fallback.invoke(msgs)


def get_tool_model(tools):
    """Primary model bound to tools; falls back to the secondary model if binding or invocation fails."""
    fb = fallback()
    fb_bound = fb.bind_tools(tools) if fb is not None else None
    try:
        return _ToolModelWithFallback(primary().bind_tools(tools), fb_bound)
    except Exception:
        if fb_bound is None:
            raise
        return fb_bound
