#!/usr/bin/env python3
"""simple-chat - entry point.

The client lives in the `simple_chat` package; this file is the command you run, and it
grew out of the first single-file version (openrouter_client.py), so its history carries
that work.

    python main.py --help
    python main.py --providers          # which providers have a key right now
    python main.py --chat               # talk, and be remembered
"""
import sys
from pathlib import Path

# Make `python /any/path/main.py` work regardless of the current directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from simple_chat.cli import main  # noqa: E402  (import after sys.path is set up)

if __name__ == "__main__":
    sys.exit(main())
