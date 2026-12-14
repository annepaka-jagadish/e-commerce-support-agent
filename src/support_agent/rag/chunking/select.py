from collections.abc import Callable

from ..models import ParsedDocument
from ..taxonomy import DocType
from .base import Chunk
from .statute import chunk_statute
from .structural import chunk_structural

_STRUCTURAL_TYPES = {
    DocType.help_page,
    DocType.faq,
    DocType.policy,
    DocType.press_release,
    DocType.distractor_page,
}
_STATUTE_TYPES = {
    DocType.statute,
    DocType.regulation,
    DocType.circular,
}


def select_chunker(doc: ParsedDocument) -> Callable[[ParsedDocument], list[Chunk]]:
    if doc.doc_type in _STATUTE_TYPES:
        return chunk_statute
    if doc.doc_type in _STRUCTURAL_TYPES:
        return chunk_structural
    return chunk_structural
