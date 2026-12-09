"""Credential-safe text for model-service diagnostics."""

from __future__ import annotations

import json
from typing import Optional


def redact_api_keys(message: str, *api_keys: Optional[str]) -> str:
    """Remove known credentials, including their escaped forms in provider errors."""
    secrets = set()
    for key in api_keys:
        if isinstance(key, str) and key and key != "EMPTY":
            secrets.update((key, repr(key)[1:-1], json.dumps(key)[1:-1]))
    for secret in sorted(secrets, key=len, reverse=True):
        message = message.replace(secret, "[REDACTED]")
    return message
