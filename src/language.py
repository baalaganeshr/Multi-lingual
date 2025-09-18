"""Language detection utilities for extracted text."""
from __future__ import annotations

from typing import Optional

try:
    from langdetect import DetectorFactory, LangDetectException, detect

    DetectorFactory.seed = 0
except ImportError:  # pragma: no cover - optional dependency
    detect = None
    LangDetectException = Exception  # type: ignore


def detect_language(text: str) -> Optional[str]:
    """Return ISO language code inferred from text, or None if unavailable."""
    if detect is None:
        return None
    cleaned = text.strip()
    if not cleaned:
        return None
    try:
        return detect(cleaned)
    except LangDetectException:
        return None


__all__ = ["detect_language"]
