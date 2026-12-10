"""Command-line interface: one-shot prompts, an interactive chat loop, and checks.

Usage
-----
    python main.py "one question"                 # prints the reply, exits
    python main.py --chat                          # remembering conversation
    python main.py --chat --session work           # a named thread
    python main.py --providers                     # which providers are usable right now
    python main.py --check-env                     # is .env kept out of git?
    python main.py --list-models gemini            # what the key can reach
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

from . import config as config_mod
from . import providers, session as session_mod, transport

EXIT_OK, EXIT_ERROR, EXIT_USAGE = 0, 1, 2

HELP = """commands inside the chat:
  /exit  /quit       leave (the thread is saved)
  /reset             forget the conversation, keep the system prompt
  /system <text>     replace the system prompt and start a fresh thread
  /model <id>        switch model, keep the thread
  /provider <name>   switch provider (and optionally model), keep the thread
  /history [n]       show the last n turns (default 10)
  /save              write the session now
  /tokens            token totals and estimated context use
  /help              this list"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="A small chat client for any OpenAI-compatible provider.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("prompt", nargs="?", help="one-shot prompt (omit it when using --chat)")
    parser.add_argument("--chat", action="store_true", help="interactive multi-turn chat")
    parser.add_argument("--provider", help=f"one of: {', '.join(providers.NAMES)}")
    parser.add_argument("--model", help="model id; overrides SIMPLE_CHAT_MODEL in .env")
    parser.add_argument("--base-url", help="API root, overriding the provider default")
    parser.add_argument("--key", help="API key; rarely needed (prefer .env)")
    parser.add_argument("--system", default="", help="system prompt")
    parser.add_argument("--session", default="default", help="session name (default: default)")
    parser.add_argument("--session-dir", help="where sessions are kept (default: ./sessions)")
    parser.add_argument("--reset", action="store_true", help="start the session empty")
    parser.add_argument("--max-tokens", type=int, help="cap on the reply length")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--context-limit", type=int,
                        help="estimated token cap; older turns are dropped past it")
    parser.add_argument("--timeout", type=int, help="seconds to wait (default 600)")
    parser.add_argument("--stream", action="store_true",
                        help="stream in one-shot mode too (default: print when complete)")
    parser.add_argument("--allow-logging", action="store_true",
                        help="let the provider retain the prompt (default: deny where supported)")
    parser.add_argument("--list-models", nargs="?", const="", metavar="KEYWORD",
                        help="list model ids the key can reach, optionally filtered")
    parser.add_argument("--providers", action="store_true",
                        help="show every supported provider and whether it has a key")
    parser.add_argument("--check-env", action="store_true",
                        help="check that .env is ignored by git")
    return parser


# --------------------------------------------------------------------------- reporting
def banner(config, session, resumed: int, path: pathlib.Path, warnings: list) -> None:
    print(f"provider : {config.provider.name}")
    print(f"model    : {config.model}")
    print(f"key      : {config.key_source}")
    if config.max_tokens is not None:
        forced = " (required by this provider)" if config.max_tokens_forced else ""
        print(f"max out  : {config.max_tokens} tokens{forced}")
    print(f"context  : trimming past ~{config.context_limit} estimated tokens")
    retention = ("prompt retention denied" if not config.allow_logging
                 and config.provider.privacy_body else "provider default policy")
    print(f"privacy  : {retention}")
    print(f"session  : {path} ({resumed} message(s) in the thread already)")
    for warning in warnings:
        print(f"warning  : {warning}", file=sys.stderr)
    print()


def provider_table(env) -> None:
    rows = config_mod.provider_report(env)
    print(f"{'provider':14s} {'key':8s} {'variable':28s} model to use")
    print("-" * 84)
    for name, state, source, _note, default in rows:
        mark = "ready" if state == "ready" else "no key"
        print(f"{name:14s} {mark:8s} {source:28s} {default}")
    print()
    for name, _state, _source, note, _default in rows:
        print(f"  {name}: {note}")
    usable_names = [r[0] for r in rows if r[1] == "ready"]
    print()
    print("usable now: " + (", ".join(usable_names) or
                            "none - copy .env.example to .env and set one key"))


def check_env() -> int:
    state, detail = config_mod.env_ignored()
    if state is True:
        print(f"ok    : {detail}")
        return EXIT_OK
    if state is False:
        print(f"FAIL  : {detail}")
        print("        add .env to .gitignore before any commit.")
        return EXIT_ERROR
    print(f"skip  : {detail}")
    return EXIT_OK


def show_history(session, limit: int) -> None:
    if not session.messages:
        print("  (the thread is empty)")
        return
    for message in session.messages[-limit:]:
        tag = "you" if message.get("role") == "user" else "ai "
        text = str(message.get("content") or "")
        print(f"  {tag} | {text.replace(chr(10), chr(10) + '      ')}")


# --------------------------------------------------------------------------- flags
def handle_utility_flags(args, env) -> int | None:
    """Flags that answer a question and exit. None means carry on."""
    if args.providers:
        provider_table(env)
        return EXIT_OK
    if args.check_env:
        return check_env()
    if args.list_models is not None:
        try:
            # No model required: this action exists to help choose one, so demanding a
            # model here would be circular.
            config = config_mod.resolve(args, env, require_model=False)
            ids = transport.list_models(config, keyword=args.list_models or None)
        except (config_mod.ConfigError, transport.TransportError) as exc:
            print(str(exc), file=sys.stderr)
            return EXIT_ERROR
        print(f"{len(ids)} model(s) for {config.provider.name}"
              + (f" matching '{args.list_models}'" if args.list_models else ""))
        for model_id in ids:
            print(f"  {model_id}")
        return EXIT_OK
    return None


# --------------------------------------------------------------------------- one-shot
def one_shot(args, config) -> int:
    if not args.prompt:
        build_parser().print_help()
        return EXIT_USAGE
    messages = ([{"role": "system", "content": args.system}] if args.system else []) + \
               [{"role": "user", "content": args.prompt}]
    started = time.time()
    try:
        text, usage = transport.chat(config, messages, stream=bool(args.stream),
                                     show=bool(args.stream))
    except transport.TransportError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_ERROR
    if not args.stream:
        print(text)
    print(f"\n--- {config.provider.name}/{config.model} | "
          f"{usage.get('prompt_tokens')}+{usage.get('completion_tokens')} tokens | "
          f"{time.time() - started:.1f}s | cost ${usage.get('cost', 0) or 0:.6f} ---",
          file=sys.stderr)
    return EXIT_OK


# --------------------------------------------------------------------------- chat loop
def handle_command(line: str, session, config, args, env):
    """Run a /command. Returns (config, keep_going)."""
    command, _, rest = line.partition(" ")
    rest = rest.strip()

    if command in ("/exit", "/quit"):
        return config, False
    if command == "/help":
        print(HELP)
    elif command == "/reset":
        session.reset()
        print("[thread cleared]")
    elif command == "/system":
        session.system = rest
        session.reset()
        print("[system prompt replaced; thread cleared]")
    elif command == "/model":
        if rest:
            session.model = config.model = rest
            print(f"[model -> {rest}]")
        else:
            print(f"[current model: {config.model}]")
    elif command == "/provider":
        name, _, model = rest.partition(" ")
        if not name:
            print(f"[current provider: {config.provider.name}]")
            print(f"[usable: {', '.join(config_mod.usable(env))}]")
        else:
            swapped = argparse.Namespace(
                provider=name.strip(), model=model.strip() or None, base_url=None, key=None,
                session_dir=str(config.session_dir), timeout=config.timeout,
                max_tokens=config.max_tokens, temperature=config.temperature,
                context_limit=config.context_limit, allow_logging=config.allow_logging,
            )
            try:
                config = config_mod.resolve(swapped, env)
            except config_mod.ConfigError as exc:
                print(f"[cannot switch: {str(exc).splitlines()[0]}]")
            else:
                print(f"[provider -> {config.provider.name} | model {config.model} "
                      f"| key {config.key_source}]")
    elif command == "/history":
        show_history(session, int(rest) if rest.isdigit() else 10)
    elif command == "/save":
        if session.path:
            session.save(session.path)
            print(f"[saved to {session.path}]")
        else:
            print("[this thread has no file yet]")
    elif command == "/tokens":
        used = session_mod.estimate_tokens(session.with_system(), session.overhead)
        totals = session.totals
        print(f"  prompt {totals.get('prompt_tokens', 0)} | "
              f"completion {totals.get('completion_tokens', 0)} | "
              f"turns {totals.get('turns', 0)} | cost ${totals.get('cost', 0.0):.6f}")
        print(f"  estimated context use: ~{used} of {config.context_limit} tokens "
              f"(includes {session.overhead} learned overhead)")
    else:
        print("unknown command - /help lists them")
    return config, True


def chat_loop(args, config, env) -> int:
    directory, warning = session_mod.resolve_dir(config.session_dir)
    warnings = [warning] if warning else []
    state, detail = config_mod.env_ignored()
    if state is False:
        warnings.append(detail + " - add it to .gitignore now")

    path = session_mod.session_path(directory, args.session)
    if args.reset and path.exists():
        path.unlink()

    if path.exists():
        try:
            session = session_mod.Session.load(path)
        except Exception as exc:
            print(f"cannot read {path} ({exc}); starting a new thread", file=sys.stderr)
            session = session_mod.Session()
    else:
        session = session_mod.Session()
    session.path = path

    if not session.provider:
        session.provider, session.model = config.provider.name, config.model
    elif session.model:
        # A stored thread keeps its own model unless the user picks one explicitly.
        config.model = session.model if not args.model else config.model
    session.system = session.system or args.system

    resumed = len(session.messages)
    mismatch = session.mismatch_warning(config.provider.name)
    if mismatch:
        warnings.append(mismatch)
    banner(config, session, resumed, path, warnings)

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
            config, keep = handle_command(line, session, config, args, env)
            if not keep:
                break
            continue

        session.add("user", line)
        view = session.with_system()
        view, dropped = session_mod.trim_for_context(view, config.context_limit,
                                                     session.overhead)
        if dropped:
            print(f"[dropped {dropped} oldest exchange(s) to stay inside the context limit]",
                  file=sys.stderr)
            session.merge_view(view)
        # Content-only estimate, used to measure the gap against the provider's own count.
        estimate_sent = session_mod.estimate_tokens(view)

        started = time.time()
        print("ai  > ", end="", flush=True)
        try:
            text, usage = transport.chat(config, view, stream=True, show=True)
        except transport.TransportError as exc:
            print(f"\n{exc}", file=sys.stderr)
            session.drop_last()          # never keep a turn that did not complete
            continue

        session.add("assistant", text)
        session.note_turn(estimate_sent, usage.get("prompt_tokens"))
        totals = session.totals
        totals["prompt_tokens"] += usage.get("prompt_tokens", 0) or 0
        totals["completion_tokens"] += usage.get("completion_tokens", 0) or 0
        totals["cost"] = round(totals.get("cost", 0.0) + (usage.get("cost", 0) or 0), 6)
        totals["turns"] += 1
        session.provider, session.model = config.provider.name, config.model

        try:
            session.save(path)
        except OSError as exc:
            print(f"warning: cannot save the session ({exc})", file=sys.stderr)
        if usage:
            print(f"      [{usage.get('prompt_tokens')}+{usage.get('completion_tokens')} tokens"
                  f" | {time.time() - started:.1f}s | ${usage.get('cost', 0) or 0:.6f}]",
                  file=sys.stderr)

    try:
        session.save(path)
        print(f"session saved to {path}")
    except OSError as exc:
        print(f"warning: cannot save the session ({exc})", file=sys.stderr)
    return EXIT_OK


# --------------------------------------------------------------------------- entry
def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    env = config_mod.load_env()

    handled = handle_utility_flags(args, env)
    if handled is not None:
        return handled

    try:
        config = config_mod.resolve(args, env)
    except config_mod.ConfigError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_USAGE

    if args.chat:
        return chat_loop(args, config, env)
    return one_shot(args, config)
