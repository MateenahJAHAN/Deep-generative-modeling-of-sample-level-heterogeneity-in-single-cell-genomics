#!/usr/bin/env python3
"""
Shared helpers for full-paper reproduction scripts.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def repo_root() -> Path:
    here = Path(__file__).resolve()
    root = here.parents[2]
    if not (root / "README.md").exists():
        raise RuntimeError(f"Repository root not detected from: {here}")
    return root


def run_cmd(cmd: list[str]) -> None:
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def py() -> str:
    return sys.executable
