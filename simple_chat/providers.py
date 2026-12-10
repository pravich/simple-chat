"""Provider registry - data, not logic.

Every provider listed here exposes an OpenAI-compatible POST <base_url>/chat/completions
endpoint. That was verified by probing each endpoint without credentials: all answered
401, 403 or 400, and none answered 404 (see docs/DESIGN.md section 2).

Adding a provider means adding one entry here. No other module needs to change.

Fields
------
base_url            API root; the chat path is appended to it.
key_env             Environment variable names accepted for the key, in priority order.
                    The first one that is set wins. Several providers accept more than
                    one name (Google ships both GEMINI_API_KEY and GOOGLE_API_KEY).
key_required        False for a local endpoint that needs no credential (Ollama).
default_model       Used only when neither --model nor SIMPLE_CHAT_MODEL is set.
                    Empty for every provider: a model name that has not been verified
                    against the user's own key may no longer exist, and silently choosing
                    one hides the choice from them. The tool asks instead.
extra_headers       Headers only this provider wants.
extra_body          Body fields only this provider accepts. Sending another provider's
                    extra fields is the classic way to turn 200s into 400s.
privacy_body        Body fields that ask the provider not to retain the prompt. Applied
                    by default and dropped when --allow-logging is given. Kept separate
                    from extra_body so the opt-out is a single switch, not a code edit.
requires_max_tokens True where the API rejects a request without max_tokens.
supports_stream_usage  True where stream_options.include_usage is honoured.
note                One line shown by --providers.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    key_env: tuple[str, ...]
    default_model: str = ""
    key_required: bool = True
    extra_headers: tuple[tuple[str, str], ...] = ()
    extra_body: tuple[tuple[str, object], ...] = ()
    privacy_body: tuple[tuple[str, object], ...] = ()
    requires_max_tokens: bool = False
    supports_stream_usage: bool = True
    # 0 means "unknown, use the global default". Set where a provider is known to have a
    # small window so the context guard trims before the request is rejected.
    context_limit: int = 0
    note: str = ""


def _hdr(**kw):
    return tuple(kw.items())


PROVIDERS: tuple[Provider, ...] = (
    Provider(
        name="openrouter",
        base_url="https://openrouter.ai/api/v1",
        key_env=("OPENROUTER_API_KEY",),
        # Deliberately no default model. Picking one silently would hide a real choice from
        # the user, and a name that is not verified against their own key may not exist.
        default_model="",
        extra_headers=_hdr(**{"HTTP-Referer": "https://github.com/pravich/simple-chat",
                              "X-Title": "simple-chat"}),
        # Ask OpenRouter not to retain the prompt for training. This field is
        # OpenRouter-only: sending it elsewhere risks a 400.
        privacy_body=(("provider", {"data_collection": "deny"}),),
        note="Router to many models, including uncensored ones. Prompt retention denied by default.",
    ),
    Provider(
        name="openai",
        base_url="https://api.openai.com/v1",
        key_env=("OPENAI_API_KEY",),
        note="Set the model explicitly, or see --list-models.",
    ),
    Provider(
        name="anthropic",
        base_url="https://api.anthropic.com/v1",
        key_env=("ANTHROPIC_API_KEY",),
        # The Anthropic chat API rejects a request without max_tokens.
        requires_max_tokens=True,
        note="Claude models. max_tokens is sent automatically.",
    ),
    Provider(
        name="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        key_env=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        note="Google AI Studio. Either GEMINI_API_KEY or GOOGLE_API_KEY works.",
    ),
    Provider(
        name="huggingface",
        base_url="https://router.huggingface.co/v1",
        key_env=("HF_TOKEN", "HUGGINGFACE_API_KEY"),
        note="Inference Providers router. Model ids look like org/model.",
    ),
    Provider(
        name="ollama",
        base_url="http://localhost:11434/v1",
        key_env=("OLLAMA_API_KEY",),
        # A local server needs no credential; some clients still insist on a non-empty key,
        # which is why --key lets you pass a dummy value.
        key_required=False,
        # A local model's window is whatever the server or Modelfile set; 4096 is the
        # common floor, so trim early rather than let the server reject the request.
        context_limit=4096,
        note="Local Ollama. No key needed. See 'ollama ls' for model names.",
    ),
)

BY_NAME = {p.name: p for p in PROVIDERS}
NAMES = tuple(p.name for p in PROVIDERS)


def get(name: str) -> Provider:
    """Look up a provider, with a helpful error naming the supported ones."""
    key = (name or "").strip().lower()
    if key in BY_NAME:
        return BY_NAME[key]
    raise LookupError(
        f"unknown provider '{name}'. Supported: {', '.join(NAMES)}"
    )
