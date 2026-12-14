"""Plain exceptions for the batch ingestion job (no HTTP semantics, so not AppError)."""


class IngestionError(Exception):
    """Base class for ingestion failures."""


class FetchBlocked(IngestionError):
    """Raised when a site blocks us (captcha, 403/429/503 after retries, robots)."""
