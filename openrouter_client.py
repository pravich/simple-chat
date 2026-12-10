#!/usr/bin/env python3
"""OpenRouter chat client with a continuous conversation.

Two modes:

  One-shot (as before):
      python3 openrouter_client.py "your question"

  Interactive chat - the model remembers what you already discussed:
      python3 openrouter_client.py --chat
      python3 openrouter_client.py --chat --session work --system "You are a reviewer."

  Chat mode keeps the whole message history, streams the reply as it is produced, and
  writes the session to disk so you can come back later and continue where you stopped.

Commands inside chat mode:
      /exit  /quit        leave (the session is saved)
      /reset              forget the conversation, keep the system prompt
      /system <text>      replace the system prompt and start a fresh thread
      /model <id>         switch model, keep the thread
      /history [n]        show the last n turns (default 10)
      /save               write the session now
      /tokens             token totals and the estimated context use
      /help               list these commands

Sessions are stored in ~/.config/openrouter-chat/<name>.json and reloaded
automatically whenever the same name is reused; override with --session-file.

Why a standalone client instead of an agent framework such as Hermes: a framework
requires tool calling, and most uncensored models on OpenRouter have no endpoint that
supports it (the provider answers HTTP 404). Talking to the API directly removes that
limitation entirely.

Only the standard library is used. The key comes from OPENROUTER_API_KEY.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request

CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS_URL = "https://openrouter.ai/api/v1/models"
DEFAULT_MODEL = "cognitivecomputations/dolphin-mistral-24b-venice-edition"
SESSION_DIR = pathlib.Path.home() / ".config" / "openrouter-chat"

# Rough characters per token. Used only for the context guard, never for billing.
CHARS_PER_TOKEN = 4.0

TOOLS = [{
    "type": "function",
    "function": {
        "name": "check_port",
        "description": "Check whether a TCP port is open on a host.",
        "parameters": {
            "type": "object",
            "properties": {"host": {"type": "string"}, "port": {"type": "integer"}},
            "required": ["host", "port"],
        },
    },
}]


# --------------------------------------------------------------------------- transport
def headers(key: str) -> dict:
    return {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        # OpenRouter uses these to attribute apps in its dashboard. Optional.
        "HTTP-Referer": "https://github.com/pravich/simple-chat",
        "X-Title": "openrouter chat client",
    }


def build_payload(model: str, messages: list, *, stream: bool, deny_logging: bool,
                  max_tokens: int | None, temperature: float | None,
                  tools: list | None = None) -> dict:
    payload = {"model": model, "messages": messages, "stream": stream}
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if max_tokens:
        payload["max_tokens"] = max_tokens
    if temperature is not None:
        payload["temperature"] = temperature
    if tools:
        payload["tools"] = tools
    if deny_logging:
        # Ask the provider not to retain the prompt. Matters for sensitive work.
        payload["provider"] = {"data_collection": "deny"}
    return payload


def stream_reply(payload: dict, key: str, timeout: int, *, show: bool) -> tuple[str, dict]:
    """Stream one reply. Returns (text, usage); prints deltas while show is true."""
    usage: dict = {}
    parts: list[str] = []
    req = urllib.request.Request(CHAT_URL, data=json.dumps(payload).encode(), headers=headers(key))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                chunk = json.loads(body)
            except Exception:
                continue
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                piece = (choice.get("delta") or {}).get("content")
                if piece:
                    parts.append(piece)
                    if show:
                        print(piece, end="", flush=True)
    if show:
        print()
    return "".join(parts), usage


def one_shot(payload: dict, key: str, timeout: int) -> tuple[str, dict]:
    payload = {k: v for k, v in payload.items() if k != "stream_options"}
    payload["stream"] = False
    req = urllib.request.Request(CHAT_URL, data=json.dumps(payload).encode(), headers=headers(key))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())
    msg = (data.get("choices") or [{}])[0].get("message", {})
    return msg.get("content") or "", data.get("usage") or {}


def estimate_tokens(messages: list) -> int:
    """Approximate token count for the context guard (estimate, not exact)."""
    return int(sum(len(str(m.get("content") or "")) + 16 for m in messages) / CHARS_PER_TOKEN)


def trim_for_context(messages: list, limit_tokens: int) -> tuple[list, int]:
    """Drop the oldest exchanges until the estimate fits. The system message is kept."""
    head = [messages[0]] if messages and messages[0].get("role") == "system" else []
    body = messages[len(head):]
    dropped = 0
    while estimate_tokens(head + body) > limit_tokens and len(body) > 2:
        body = body[2:]
        dropped += 1
    return head + body, dropped


# --------------------------------------------------------------------------- session
class Session:
    def __init__(self, path: pathlib.Path, model: str, system: str):
        self.path = path
        self.model = model
        self.system = system
        self.messages: list[dict] = []
        self.totals = {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}

    @classmethod
    def load_or_new(cls, path: pathlib.Path, model: str, system: str) -> "Session":
        s = cls(path, model, system)
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                return s
            s.model = data.get("model") or model
            s.system = data.get("system") or system
            s.messages = data.get("messages") or []
            s.totals = data.get("totals") or s.totals
        return s

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({
            "model": self.model, "system": self.system, "messages": self.messages,
            "totals": self.totals, "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    def with_system(self) -> list:
        head = [{"role": "system", "content": self.system}] if self.system else []
        return head + self.messages

    def add(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})

    def merge_generation(self, trimmed: list) -> None:
        """Keep the stored thread in step with the trimmed view the model received."""
        self.messages = [m for m in trimmed if m.get("role") != "system"]

    def reset(self) -> None:
        self.messages = []


# --------------------------------------------------------------------------- commands
HELP = """commands:
  /exit /quit     leave (the session is saved)
  /reset          forget the conversation, keep the system prompt
  /system <text>  replace the system prompt and start a fresh thread
  /model <id>     switch model, keep the thread
  /history [n]    show the last n turns (default 10)
  /save           write the session now
  /tokens         token totals and estimated context use
  /help           this list"""


def show_history(session: Session, n: int) -> None:
    if not session.messages:
        print("  (the thread is empty)")
        return
    for m in session.messages[-n:]:
        tag = "you" if m.get("role") == "user" else "ai "
        print(f"  {tag} | {str(m.get('content') or '').replace(chr(10), chr(10) + '      ')}")


def probe_tools(key: str, model: str) -> tuple[bool | None, str]:
    """Return (supported, explanation). None means an unrelated error occurred."""
    messages = [{"role": "user", "content": "Use the check_port tool to check port 443 on example.com."}]
    payload = build_payload(model, messages, stream=False, deny_logging=True,
                            max_tokens=200, temperature=None, tools=TOOLS)
    try:
        text, _ = one_shot(payload, key, 120)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        if "tool use" in body or "tool_compat" in body:
            return False, "no tool-capable endpoint (the provider disables it)"
        return None, f"HTTP {exc.code}: {body[:160]}"
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    # one_shot returns text only, so re-check with a non-streaming call for tool_calls.
    req = urllib.request.Request(CHAT_URL, data=json.dumps(payload).encode(), headers=headers(key))
    data = json.loads(urllib.request.urlopen(req, timeout=120).read())
    msg = (data.get("choices") or [{}])[0].get("message", {})
    if msg.get("tool_calls"):
        return True, "supported (answered with a tool call)"
    return False, f"not parsed as a tool call; answered as text: {str(text)[:80]!r}"


def list_models(key: str, keyword: str | None = None) -> None:
    req = urllib.request.Request(MODELS_URL, headers={"Authorization": f"Bearer {key}"})
    data = json.loads(urllib.request.urlopen(req, timeout=60).read())["data"]
    if keyword:
        data = [m for m in data if keyword.lower() in m["id"].lower()]
    print(f"{len(data)} model(s)" + (f" matching '{keyword}'" if keyword else ""))
    for m in sorted(data, key=lambda x: x["id"])[:60]:
        price = m.get("pricing", {})
        print(f"  {m['id']:62s} ctx={m.get('context_length')} "
              f"in={price.get('prompt')} out={price.get('completion')}")


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="?", help="one-shot prompt (omit it when using --chat)")
    ap.add_argument("--chat", action="store_true", help="interactive multi-turn chat")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--system", default="")
    ap.add_argument("--session", default="default", help="session name (default: default)")
    ap.add_argument("--session-file", default="", help="explicit session file path")
    ap.add_argument("--reset", action="store_true", help="start the session empty")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--context-limit", type=int, default=100000,
                    help="estimated token cap; older turns are dropped past it (default 100000)")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--allow-logging", action="store_true",
                    help="let the provider retain the prompt (default: deny)")
    ap.add_argument("--probe-tools", action="store_true")
    ap.add_argument("--list-models", nargs="?", const="", metavar="KEYWORD")
    args = ap.parse_args()

    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        print("OPENROUTER_API_KEY is not set", file=sys.stderr)
        return 2

    if args.list_models is not None:
        list_models(key, args.list_models or None)
        return 0

    if args.probe_tools:
        ok, why = probe_tools(key, args.model)
        label = {True: "SUPPORTED", False: "NOT SUPPORTED", None: "ERROR"}[ok]
        print(f"{label:14s} {args.model}\n               {why}")
        return 0 if ok else 1

    deny = not args.allow_logging

    # ---------------------------------------------------------------- one-shot
    if not args.chat:
        if not args.prompt:
            ap.print_help()
            return 2
        messages = ([{"role": "system", "content": args.system}] if args.system else []) + \
                   [{"role": "user", "content": args.prompt}]
        payload = build_payload(args.model, messages, stream=False, deny_logging=deny,
                                max_tokens=args.max_tokens, temperature=args.temperature)
        t0 = time.time()
        try:
            text, usage = one_shot(payload, key, args.timeout)
        except urllib.error.HTTPError as exc:
            print(f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:400]}", file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        print(text)
        print(f"\n--- {args.model} | {usage.get('prompt_tokens')}+{usage.get('completion_tokens')} tokens "
              f"| {time.time() - t0:.1f}s | cost ${usage.get('cost', 0):.6f} ---", file=sys.stderr)
        return 0

    # ---------------------------------------------------------------- chat mode
    path = pathlib.Path(args.session_file) if args.session_file else SESSION_DIR / f"{args.session}.json"
    if args.reset and path.exists():
        path.unlink()
    session = Session.load_or_new(path, args.model, args.system)

    print(f"model   : {session.model}")
    print(f"session : {path} ({len(session.messages)} message(s) already in the thread)")
    if session.system:
        print(f"system  : {session.system[:100]}")
    print("type /help for commands, /exit to leave\n")

    while True:
        try:
            if sys.stdin.isatty():
                line = input("you> ")
            else:
                line = sys.stdin.readline()
                if not line:
                    break
                line = line.rstrip("\n")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        line = line.strip()
        if not line:
            continue

        if line.startswith("/"):
            cmd, _, rest = line.partition(" ")
            rest = rest.strip()
            if cmd in ("/exit", "/quit"):
                break
            if cmd == "/help":
                print(HELP)
            elif cmd == "/reset":
                session.reset()
                print("[thread cleared]")
            elif cmd == "/system":
                session.system = rest
                session.reset()
                print("[system prompt replaced; thread cleared]")
            elif cmd == "/model":
                if rest:
                    session.model = rest
                    print(f"[model -> {rest}]")
                else:
                    print(f"[current model: {session.model}]")
            elif cmd == "/history":
                show_history(session, int(rest) if rest.isdigit() else 10)
            elif cmd == "/save":
                session.save()
                print(f"[saved to {session.path}]")
            elif cmd == "/tokens":
                used = estimate_tokens(session.with_system())
                print(f"  prompt {session.totals['prompt_tokens']} | completion "
                      f"{session.totals['completion_tokens']} | cost ${session.totals['cost']:.6f}")
                print(f"  estimated context use: ~{used} of {args.context_limit} tokens")
            else:
                print("unknown command - /help lists them")
            continue

        session.add("user", line)
        messages = session.with_system()
        if args.context_limit:
            messages, dropped = trim_for_context(messages, args.context_limit)
            if dropped:
                print(f"[dropped {dropped} oldest exchange(s) to stay inside the context limit]",
                      file=sys.stderr)
                session.merge_generation(messages)

        payload = build_payload(session.model, messages, stream=True, deny_logging=deny,
                                max_tokens=args.max_tokens, temperature=args.temperature)
        t0 = time.time()
        print("ai > ", end="", flush=True)
        try:
            text, usage = stream_reply(payload, key, args.timeout, show=True)
        except urllib.error.HTTPError as exc:
            print(f"\nHTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:400]}", file=sys.stderr)
            session.messages.pop()           # drop a turn that never completed
            continue
        except Exception as exc:
            print(f"\n{type(exc).__name__}: {exc}", file=sys.stderr)
            session.messages.pop()
            continue

        session.add("assistant", text)
        session.totals["prompt_tokens"] += usage.get("prompt_tokens", 0) or 0
        session.totals["completion_tokens"] += usage.get("completion_tokens", 0) or 0
        session.totals["cost"] += usage.get("cost", 0) or 0
        session.save()
        if usage:
            print(f"      [{usage.get('prompt_tokens')}+{usage.get('completion_tokens')} tokens | "
                  f"{time.time() - t0:.1f}s | ${usage.get('cost', 0):.6f}]", file=sys.stderr)

    session.save()
    print(f"session saved to {session.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
