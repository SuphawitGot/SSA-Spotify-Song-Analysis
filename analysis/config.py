"""Project paths and settings loaded from the environment (.env)."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

load_dotenv(ROOT / ".env")


def require(name: str) -> str:
    """Return an environment variable, or fail with a message saying where to set it."""
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is not set. Copy .env.example to .env and fill it in.")
    return value


def optional(name: str) -> str | None:
    value = os.getenv(name, "").strip()
    return value or None
