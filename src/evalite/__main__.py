"""Allow running the CLI via `python -m evalite`."""

from __future__ import annotations

import sys

from evalite.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
