from typing import Any

import litellm


def estimate_litellm_token_usage(
    model_name: str, messages: list[dict], *, tools: list[dict] | None = None
) -> dict[str, Any] | None:
    """Best-effort prompt token estimate using LiteLLM model metadata."""
    try:
        try:
            tokens = litellm.token_counter(model=model_name, messages=messages, tools=tools)
        except TypeError:
            tokens = litellm.token_counter(model=model_name, messages=messages)
    except Exception:
        return None
    try:
        context_window = litellm.get_max_tokens(model_name)
    except Exception:
        context_window = None
    return {"tokens": int(tokens), "context_window": context_window}
