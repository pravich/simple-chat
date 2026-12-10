"""Session storage: one JSON file per conversation, inside the project by default.

Why not ~/.config: the tool should survive being copied, containerised, or run under a
different account. A session kept next to the project travels with it and needs no
assumption about HOME. `SIMPLE_CHAT_SESSION_DIR` and --session-dir move it anywhere.

Writes are atomic (temp file, then rename) so an interrupted write leaves the previous
session intact instead of a truncated file.
"""
from __future__ import annotations

import json
import os
import pathlib
import tempfile
import time
from dataclasses import dataclass, field

FORMAT_VERSION = 1


@dataclass
class Session:
    provider: str = ""
    model: str = ""
    system: str = ""
    messages: list = field(default_factory=list)
    totals: dict = field(default_factory=lambda: {
        "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0, "turns": 0,
    })
    created: str = ""
    updated: str = ""
    # Gap between our characters-per-token estimate and the provider's own count, learned
    # from the usage numbers the API reports. See note_turn().
    overhead: int = 0
    # Where this session lives, once it has been loaded or saved. Not written to the file.
    path: pathlib.Path | None = None

    # ---------------------------------------------------------------- disk
    @classmethod
    def load(cls, path: pathlib.Path) -> "Session":
        data = json.loads(path.read_text(encoding="utf-8"))
        session = cls(
            provider=data.get("provider") or "",
            model=data.get("model") or "",
            system=data.get("system") or "",
            messages=data.get("messages") or [],
            totals=data.get("totals") or {},
            created=data.get("created") or "",
            updated=data.get("updated") or "",
            overhead=data.get("overhead") or 0,
        )
        for key, default in (("prompt_tokens", 0), ("completion_tokens", 0),
                             ("cost", 0.0), ("turns", 0)):
            session.totals.setdefault(key, default)
        session.path = path
        return session

    def save(self, path: pathlib.Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.created = self.created or now
        self.updated = now
        blob = {
            "version": FORMAT_VERSION,
            "provider": self.provider,
            "model": self.model,
            "system": self.system,
            "messages": self.messages,
            "totals": self.totals,
            "overhead": self.overhead,
            "created": self.created,
            "updated": self.updated,
        }
        # Write beside the target, then rename: either the old file or the new one exists.
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(blob, handle, ensure_ascii=False, indent=2)
            os.replace(tmp, path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    # ---------------------------------------------------------------- thread
    def with_system(self) -> list:
        head = [{"role": "system", "content": self.system}] if self.system else []
        return head + self.messages

    def add(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})

    def drop_last(self) -> None:
        if self.messages:
            self.messages.pop()

    def merge_view(self, trimmed: list) -> None:
        """Keep the stored thread in step with the trimmed view the model actually saw."""
        self.messages = [m for m in trimmed if m.get("role") != "system"]

    def reset(self) -> None:
        self.messages = []

    def note_turn(self, estimated: int, reported: int | None) -> None:
        """Learn the gap between our estimate and the provider's real count.

        The provider counts its own chat template and any prompt it injects, which a
        characters-per-token guess cannot see. On a live run the estimate for a short thread
        read 67 while the provider had counted 1771 prompt tokens. Tracking the largest gap
        seen keeps the context guard honest instead of letting a thread grow far past the
        model's real window.
        """
        try:
            gap = int(reported) - int(estimated)
        except (TypeError, ValueError):
            return
        if gap > 0:
            self.overhead = max(self.overhead, gap)

    def mismatch_warning(self, provider: str) -> str | None:
        """A thread started elsewhere can be continued, but say so."""
        if self.provider and self.provider != provider and self.messages:
            return (f"this session was started with provider '{self.provider}' "
                    f"and {len(self.messages)} message(s) of history will be sent to "
                    f"'{provider}'")
        return None


def estimate_tokens(messages: list, overhead: int = 0) -> int:
    """Rough token estimate for the context guard only; never for billing.

    `overhead` is the learned gap from the provider's own count (see Session.note_turn).
    """
    return int(sum(len(str(m.get("content") or "")) + 16 for m in messages) / 4.0) + int(overhead or 0)


def trim_for_context(messages: list, limit: int, overhead: int = 0) -> tuple[list, int]:
    """Drop the oldest exchanges until the estimate fits; keep any system message."""
    head = [messages[0]] if messages and messages[0].get("role") == "system" else []
    body = messages[len(head):]
    dropped = 0
    while estimate_tokens(head + body, overhead) > limit and len(body) > 2:
        body = body[2:]
        dropped += 1
    return head + body, dropped


def resolve_dir(requested: pathlib.Path) -> tuple[pathlib.Path, str | None]:
    """Return (usable directory, warning). Falls back instead of failing outright.

    A session directory that cannot be written (read-only checkout, a mounted source tree)
    should not stop the conversation - it should say where the sessions went instead.
    """
    try:
        requested.mkdir(parents=True, exist_ok=True)
        probe = requested / ".write-test"
        probe.write_text("", encoding="utf-8")
        probe.unlink()
        return requested, None
    except OSError as exc:
        fallback = pathlib.Path(tempfile.gettempdir()) / "simple-chat-sessions"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback, (f"cannot write to {requested} ({exc.strerror or exc}) - "
                          f"sessions will be kept in {fallback} for this run")


def session_path(directory: pathlib.Path, name: str) -> pathlib.Path:
    safe = "".join(ch for ch in name if ch.isalnum() or ch in "-_.") or "default"
    return directory / f"{safe}.json"
