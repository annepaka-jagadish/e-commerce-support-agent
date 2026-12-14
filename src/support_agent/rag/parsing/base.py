from typing import Protocol

from ..models import RawExtraction


class Parser(Protocol):
    def parse(
        self, raw_bytes: bytes, *, doc_id: str, source: str, source_url: str
    ) -> RawExtraction: ...
