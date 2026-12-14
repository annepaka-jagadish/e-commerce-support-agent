from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .taxonomy import AuthorityLevel, DocType, Language, Layer


class Heading(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    level: int
    text: str
    line_no: int


class RawExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str
    source: str
    source_url: str
    raw_title: str
    raw_markdown: str
    extractor: Literal["html", "pdf", "statute_json"]
    warnings: list[str] = Field(default_factory=list)


class ParsedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str
    source: str
    doc_type: DocType
    layer: Layer
    store: str
    authority_level: AuthorityLevel
    title: str
    markdown: str
    headings: list[Heading]
    language: Language
    source_url: str
    effective_date: date | None = None
    bytes_in: int
    chars_out: int
    warnings: list[str] = Field(default_factory=list)
