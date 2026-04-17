import json
import logging
from typing import Any, Dict, Optional, Tuple
from urllib import parse, request
from urllib.error import HTTPError, URLError

from app.core.config import Settings

logger = logging.getLogger(__name__)

# Basic maps for provider switching
_OPENAI_COMPAT_ALIASES = {"", "openai_compatible", "openai", "openrouter", "groq", "together", "mistral", "deepseek"}
_LITELLM_ALIASES = {"litellm", "llmlite"}


def generate_text(system: str, user: str, settings: Settings) -> Optional[str]:
    # Main entry point for LLM interaction. Handles provider selection and error catch.
    provider, url, api_key, model = _resolve_runtime_config(settings)
    
    if provider == "litellm":
        return _generate_text_with_litellm(system=system, user=user, settings=settings, model=model)

    if not (provider and url and model):
        return None

    headers = _build_headers(provider, api_key, settings)
    data = json.dumps(_build_payload(provider, model, system, user, settings)).encode("utf-8")
    
    req = request.Request(url=url, data=data, headers=headers, method="POST")
    try:
        with request.urlopen(req, timeout=settings.llm_timeout_seconds) as res:
            body = res.read().decode("utf-8")
        parsed = json.loads(body)
        text = _extract_text(provider, parsed)
        return text.strip() if isinstance(text, str) else None
    except Exception as exc:
        # Catch-all for connection or parsing errors
        logger.warning(f"LLM call failed: {exc}")
    return None


def _resolve_runtime_config(settings: Settings) -> Tuple[str, str, str, str]:
    # Logic to figure out which URL/Key to use based on env vars
    provider = (settings.llm_provider or "").strip().lower()
    api_key = (settings.llm_api_key or "").strip()
    api_url = (settings.llm_api_url or "").strip()
    model = (settings.llm_model or "").strip()

    if not provider:
        # Fallback to key-based detection if provider isn't explicit
        if settings.openrouter_api_key or settings.openai_api_key:
            provider = "openai_compatible"

    if not api_key:
        api_key = settings.openrouter_api_key or settings.openai_api_key

    if not model:
        model = settings.openrouter_model if settings.openrouter_api_key else "gpt-3.5-turbo"

    if not api_url:
        if settings.openrouter_api_key:
            api_url = settings.openrouter_base_url
        elif settings.openai_api_key:
            api_url = "https://api.openai.com/v1"

    provider = _normalize_provider(provider)

    if provider == "openai_compatible":
        api_url = api_url.rstrip("/") + "/chat/completions"
    elif provider == "anthropic":
        api_url = api_url.rstrip("/") + "/v1/messages" if not api_url.endswith("/v1/messages") else api_url
    elif provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        if api_key:
            url += f"?key={api_key}"
        api_url = url

    return provider, api_url, api_key, model


def _normalize_provider(raw: str) -> str:
    p = (raw or "").strip().lower()
    if p in _LITELLM_ALIASES: return "litellm"
    if p in _OPENAI_COMPAT_ALIASES: return "openai_compatible"
    return p


def _build_headers(provider: str, api_key: str, settings: Settings) -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if provider == "anthropic":
        headers["x-api-key"] = api_key
        headers["anthropic-version"] = settings.llm_anthropic_version
    elif api_key and provider != "gemini":
        headers["Authorization"] = f"Bearer {api_key}"

    # Allow custom overrides
    extra = (settings.llm_extra_headers_json or "").strip()
    if extra:
        try:
            headers.update(json.loads(extra))
        except:
            pass
    return headers


def _build_payload(provider: str, model: str, system: str, user: str, settings: Settings) -> Dict[str, Any]:
    if provider == "anthropic":
        return {
            "model": model,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "temperature": settings.llm_temperature,
            "max_tokens": settings.llm_max_tokens,
        }
    if provider == "gemini":
        return {
            "contents": [{"parts": [{"text": f"System: {system}\n\nUser: {user}"}]}],
            "generationConfig": {"temperature": settings.llm_temperature, "maxOutputTokens": settings.llm_max_tokens}
        }
    return {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": settings.llm_temperature,
        "max_tokens": settings.llm_max_tokens,
    }


def _extract_text(provider: str, data: Dict[str, Any]) -> Optional[str]:
    try:
        if provider == "anthropic":
            return data["content"][0]["text"]
        if provider == "gemini":
            return data["candidates"][0]["content"]["parts"][0]["text"]
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None


def _generate_text_with_litellm(system: str, user: str, settings: Settings, model: str) -> Optional[str]:
    # LiteLLM adapter for generic provider support
    try:
        import litellm
        kwargs = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": settings.llm_temperature,
            "max_tokens": settings.llm_max_tokens,
            "timeout": settings.llm_timeout_seconds,
            "api_base": settings.llm_api_url,
            "api_key": settings.llm_api_key
        }
        response = litellm.completion(**{k: v for k, v in kwargs.items() if v})
        return response.choices[0].message.content
    except Exception as e:
        logger.warning(f"LiteLLM call failed: {e}")
        return None
