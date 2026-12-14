"""Retrieval error codes.

These are annotation codes on a per-query failure, NOT HTTP errors.
A single query erroring does not fail the whole retrieve action — see
RetrievedBundle.status == "partial" in types.py.
"""

from __future__ import annotations

from enum import StrEnum


class RetrievalErrorCode(StrEnum):
    EMBED_FAILED = "EMBED_FAILED"
    SEARCH_TIMEOUT = "SEARCH_TIMEOUT"
    SEARCH_FAILED = "SEARCH_FAILED"
    EMPTY_QUERY = "EMPTY_QUERY"
