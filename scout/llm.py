"""LLM access: provider-agnostic model factory, structured output with retry + fallback model."""
import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

load_dotenv()


class LLMError(RuntimeError):
    pass


def _init_model(name):
    api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise LLMError("Set OPENROUTER_API_KEY in .env to use OpenRouter.")
    return init_chat_model(
        name,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
    )


@lru_cache
def primary():
    return _init_model(os.getenv("SCOUT_MODEL", "openai:openai/gpt-4o-mini"))


@lru_cache
def fallback():
    name = os.getenv("SCOUT_FALLBACK_MODEL")
    return _init_model(name) if name else None


def structured_call(schema, messages, attempts: int = 2):
    """Pydantic-structured output. Retries the primary model with the validation error fed back,
    then tries the fallback model. Raises LLMError only if everything fails."""
    models = [primary()] * attempts + ([fallback()] if fallback() else [])
    msgs, last = list(messages), None
    for model in models:
        try:
            out = model.with_structured_output(schema).invoke(msgs)
            return schema.model_validate(out) if isinstance(out, dict) else out
        except Exception as e:  # malformed output, provider error, timeout...
            last = f"[{getattr(model, 'model', None) or getattr(model, 'model_name', type(model).__name__)}] {e}"
            msgs = list(messages) + [HumanMessage(
                f"Your previous output was invalid ({type(e).__name__}: {str(e)[:300]}). "
                "Return output that matches the schema exactly.")]
    raise LLMError(f"Structured call for {schema.__name__} failed: {last}")


def get_tool_model(tools):
    """Primary model bound to tools; falls back to the secondary model if binding fails."""
    try:
        return primary().bind_tools(tools)
    except Exception:
        fb = fallback()
        if fb is None:
            raise
        return fb.bind_tools(tools)
