"""Configuration: read .env, layer it under the real environment, resolve everything.

Precedence, highest first:

    1. command-line flag        (--provider, --model, --base-url, --key, --session-dir)
    2. real environment         (SIMPLE_CHAT_*, OPENROUTER_API_KEY, ...)
    3. the .env file next to the project
    4. the provider registry default

A real environment variable always beats the file, so a container or CI job can override
a checked-out .env without editing anything.

The file is intentionally NOT loaded into os.environ: the lookup order is applied by
`Env`, which keeps a value from .env from looking like a value the user exported.
"""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
from dataclasses import dataclass

from . import providers

DEFAULT_CONTEXT_LIMIT = 100000
DEFAULT_TIMEOUT = 600
# Sent when a provider requires max_tokens and the user did not choose a value.
DEFAULT_MAX_TOKENS = 4096

ENV_PROVIDER = "SIMPLE_CHAT_PROVIDER"
ENV_MODEL = "SIMPLE_CHAT_MODEL"
ENV_BASE_URL = "SIMPLE_CHAT_BASE_URL"
ENV_SESSION_DIR = "SIMPLE_CHAT_SESSION_DIR"
ENV_TIMEOUT = "SIMPLE_CHAT_TIMEOUT"
ENV_MAX_TOKENS = "SIMPLE_CHAT_MAX_TOKENS"
ENV_CONTEXT_LIMIT = "SIMPLE_CHAT_CONTEXT_LIMIT"
ENV_TEMPERATURE = "SIMPLE_CHAT_TEMPERATURE"


class ConfigError(Exception):
    """A problem the user can fix by editing .env or passing a flag."""


# --------------------------------------------------------------------------- project
def project_root() -> pathlib.Path:
    """Directory that holds main.py, found from this file - not from the current cwd."""
    return pathlib.Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- .env
def parse_env_file(path: pathlib.Path) -> dict:
    """Parse a small KEY=VALUE file.

    Handles blank lines, '#' comments, an optional leading 'export', surrounding single
    or double quotes, and '#' after an unquoted value. It deliberately does NOT expand
    $VARIABLES or handle multi-line values: a config file for a chat client should stay
    obvious, and a half-implemented shell parser is worse than none.
    """
    out: dict = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        name, sep, value = line.partition("=")
        if not sep:
            continue
        name = name.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif "#" in value:
            value = value.split("#", 1)[0].rstrip()
        if name:
            out[name] = value
    return out


class Env:
    """Lookup over (real environment, then .env file)."""

    def __init__(self, file_values: dict | None = None):
        self.file_values = file_values or {}

    def get(self, name: str) -> str | None:
        value = os.environ.get(name)
        if value is not None and value != "":
            return value
        value = self.file_values.get(name)
        if value is not None and value != "":
            return value
        return None

    def find(self, names) -> tuple[str, str] | None:
        """Return (variable_name, value) for the first name that is set."""
        for name in names:
            value = self.get(name)
            if value:
                return name, value
        return None


def load_env(path: pathlib.Path | None = None) -> Env:
    path = path or project_root() / ".env"
    return Env(parse_env_file(path))


# --------------------------------------------------------------------------- config
@dataclass
class Config:
    provider: providers.Provider
    model: str
    base_url: str
    key: str | None
    key_source: str          # variable name, "--key", "not required", or "missing"
    session_dir: pathlib.Path
    timeout: int
    max_tokens: int | None
    max_tokens_forced: bool  # True when the provider demands the value
    temperature: float | None
    context_limit: int
    allow_logging: bool

    @property
    def chat_url(self) -> str:
        return self.base_url.rstrip("/") + "/chat/completions"

    @property
    def models_url(self) -> str:
        return self.base_url.rstrip("/") + "/models"


def _as_int(value, name: str) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{name} must be a whole number, got {value!r}")


def _from(args, env: Env, flag: str, variable: str):
    """Read a value, preferring the flag. Returns (value, name to blame in an error)."""
    given = getattr(args, flag, None)
    if given is not None and given != "":
        return given, "--" + flag.replace("_", "-")
    return env.get(variable), variable


def _as_float(value, name: str) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{name} must be a number, got {value!r}")


def resolve(args, env: Env | None = None, root: pathlib.Path | None = None,
            require_model: bool = True) -> Config:
    """Turn parsed flags plus the environment into a ready Config.

    require_model is False for actions that only need a key and a URL - above all
    --list-models, which exists to help choose a model. Requiring a model there would make
    the advice "run --list-models to find one" a dead end.
    """
    env = env if env is not None else load_env()
    root = root or project_root()

    provider_name = (getattr(args, "provider", None) or env.get(ENV_PROVIDER) or "openrouter")
    try:
        provider = providers.get(provider_name)
    except LookupError as exc:
        raise ConfigError(str(exc))

    base_url = (getattr(args, "base_url", None) or env.get(ENV_BASE_URL)
                or provider.base_url)

    # The key is resolved before the model: a provider with no key cannot be used at all,
    # so that is the first thing to say, not a missing model name.
    key = getattr(args, "key", None)
    if key:
        key_source = "--key"
    else:
        found = env.find(provider.key_env)
        if found:
            key_source, key = found[0], found[1]
        elif provider.key_required:
            # This is the message the user asked for: say plainly that the provider cannot
            # be used because no key is configured, and name the variable to set.
            raise ConfigError(
                f"provider '{provider.name}' cannot be used: no API key found.\n"
                f"  Set one of {', '.join(provider.key_env)} in .env "
                f"(copy .env.example to .env first).\n"
                f"  Providers you can use right now: "
                + (", ".join(usable(env)) or "none")
            )
        else:
            key_source, key = "not required", None

    model = (getattr(args, "model", None) or env.get(ENV_MODEL) or provider.default_model)
    if not model and require_model:
        raise ConfigError(
            f"no model selected for provider '{provider.name}'.\n"
            f"  Put this in .env (copy .env.example to .env first):\n"
            f"      {ENV_MODEL}=<the model id you want>\n"
            f"  Or name one for a single run:  --model <id>\n"
            f"  Run with --list-models to see what your key can reach.\n"
            f"  No default is shipped on purpose: a model name that has not been checked\n"
            f"  against your own key may no longer exist, and picking one silently would\n"
            f"  hide the decision from you."
        )

    timeout_raw, timeout_name = _from(args, env, "timeout", ENV_TIMEOUT)
    timeout = _as_int(timeout_raw, timeout_name) or DEFAULT_TIMEOUT

    max_raw, max_name = _from(args, env, "max_tokens", ENV_MAX_TOKENS)
    max_tokens = _as_int(max_raw, max_name)
    forced = False
    if max_tokens is None and provider.requires_max_tokens:
        max_tokens, forced = DEFAULT_MAX_TOKENS, True

    temp_raw, temp_name = _from(args, env, "temperature", ENV_TEMPERATURE)
    temperature = _as_float(temp_raw, temp_name)

    limit_raw, limit_name = _from(args, env, "context_limit", ENV_CONTEXT_LIMIT)
    limit = _as_int(limit_raw, limit_name)
    if not limit:
        limit = provider.context_limit or DEFAULT_CONTEXT_LIMIT

    raw_dir = getattr(args, "session_dir", None) or env.get(ENV_SESSION_DIR) or "sessions"
    session_dir = pathlib.Path(raw_dir)
    if not session_dir.is_absolute():
        session_dir = root / session_dir

    return Config(
        provider=provider,
        model=model,
        base_url=base_url,
        key=key,
        key_source=key_source,
        session_dir=session_dir,
        timeout=timeout,
        max_tokens=max_tokens,
        max_tokens_forced=forced,
        temperature=temperature,
        context_limit=limit,
        allow_logging=bool(getattr(args, "allow_logging", False)),
    )


# --------------------------------------------------------------------------- helpers
def usable(env: Env | None = None) -> list:
    """Provider names that can be used right now: a key is present, or none is needed."""
    env = env if env is not None else load_env()
    out = []
    for p in providers.PROVIDERS:
        if not p.key_required or env.find(p.key_env):
            out.append(p.name)
    return out


def provider_report(env: Env | None = None) -> list:
    """Rows for --providers: (name, key state, variable found or expected, note, model).

    The model column shows what a run would actually use - the configured model when one
    is set, otherwise the registry default, otherwise an explicit reminder that a model
    still has to be chosen.
    """
    env = env if env is not None else load_env()
    configured = env.get(ENV_MODEL) or ""
    rows = []
    for p in providers.PROVIDERS:
        found = env.find(p.key_env)
        if not p.key_required:
            state, source = "ready", "(no key needed)"
        elif found:
            state, source = "ready", found[0]
        else:
            state, source = "no key", " or ".join(p.key_env)
        model = configured or p.default_model or f"(set {ENV_MODEL})"
        rows.append((p.name, state, source, p.note, model))
    return rows


def env_ignored(root: pathlib.Path | None = None, name: str = ".env") -> tuple[bool | None, str]:
    """Is the file ignored by git? Returns (state, detail); None means it could not tell.

    This is the safety check behind --check-env: a .env holding a real key must never be
    committed, and the failure is silent without it.
    """
    root = root or project_root()
    if shutil.which("git") is None:
        return None, "the git command is not available"
    if not (root / ".git").exists():
        return None, "this directory is not a git repository"
    if not (root / name).exists():
        return None, f"{name} does not exist yet"
    try:
        proc = subprocess.run(["git", "check-ignore", "-q", name], cwd=str(root),
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=20)
    except Exception as exc:                      # pragma: no cover - defensive
        return None, f"check failed: {type(exc).__name__}"
    if proc.returncode == 0:
        return True, f"{name} is ignored by git"
    if proc.returncode == 1:
        return False, f"{name} is NOT ignored by git - it can be committed by accident"
    return None, f"git check-ignore exited {proc.returncode}"
