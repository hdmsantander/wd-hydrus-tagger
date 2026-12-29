#!/usr/bin/env python3
"""Entry point for WD Hydrus Tagger."""

import os
import sys
from pathlib import Path


def main():
    repo = Path(__file__).resolve().parent
    # Parse args before importing backend.app so --help works without FastAPI installed.
    from backend.logging_setup import parse_server_args

    parse_server_args(sys.argv[1:])
    from backend.app import run_cli

    run_cli(repo_root=repo, app_target="backend.app:app")


if __name__ == "__main__":
    main()
