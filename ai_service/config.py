"""Load application configuration from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the ai_service directory.
load_dotenv(Path(__file__).resolve().parent / ".env")

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "").strip()
NVIDIA_BASE_URL = os.getenv(
    "NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"
).strip()
NVIDIA_MODEL = os.getenv("NVIDIA_MODEL", "").strip()
BUSINESS_API_URL = os.getenv("BUSINESS_API_URL", "http://127.0.0.1:8000").strip().rstrip("/")
NVIDIA_EMBEDDING_MODEL = os.getenv("NVIDIA_EMBEDDING_MODEL", "").strip()

_PLACEHOLDER_VALUES = {
    "NVIDIA_API_KEY": "your_api_key",
    "NVIDIA_MODEL": "your_supported_model_id",
    "NVIDIA_EMBEDDING_MODEL": "your_supported_embedding_model",
}


def validate_config() -> None:
    """Raise ValueError if required NVIDIA NIM settings are missing or unset."""
    values = {
        "NVIDIA_API_KEY": NVIDIA_API_KEY,
        "NVIDIA_BASE_URL": NVIDIA_BASE_URL,
        "NVIDIA_MODEL": NVIDIA_MODEL,
    }
    missing = [
        name
        for name, value in values.items()
        if not value or value == _PLACEHOLDER_VALUES.get(name)
    ]
    if missing:
        raise ValueError(
            "Missing or placeholder environment variables in .env: "
            + ", ".join(missing)
        )


def validate_embedding_config() -> None:
    """Raise ValueError if NVIDIA NIM embedding settings are missing or unset."""
    values = {
        "NVIDIA_API_KEY": NVIDIA_API_KEY,
        "NVIDIA_BASE_URL": NVIDIA_BASE_URL,
        "NVIDIA_EMBEDDING_MODEL": NVIDIA_EMBEDDING_MODEL,
    }
    missing = [
        name
        for name, value in values.items()
        if not value or value == _PLACEHOLDER_VALUES.get(name)
    ]
    if missing:
        raise ValueError(
            "Missing or placeholder embedding environment variables in .env: "
            + ", ".join(missing)
        )
