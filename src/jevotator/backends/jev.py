"""Jev preset for the OpenRouter Decisions API backend."""

from __future__ import annotations

from .decisions import DecisionsBackend


class JevBackend(DecisionsBackend):
    """Decisions API backend defaulting to TypeSafe's Jev model (`typesafe/jev-1.13`)."""

    name = "jev"
    DEFAULT_MODEL = "typesafe/jev-1.13"
    MODEL_ENV = "JEV_MODEL"
    DEFAULT_USD_PER_CALL = 0.00012
