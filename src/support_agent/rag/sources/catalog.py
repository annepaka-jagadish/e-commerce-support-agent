"""Declarative list of known-URL documents (HTML or PDF) for layers 2-6."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Item:
    doc_id: str
    url: str
    title: str
    layer: int
    store: str  # "n/a" for non-retailer sources
    doc_type: str


ITEMS: list[Item] = [
    Item(
        "ecom_rules_2020",
        "http://egazette.nic.in/WriteReadData/2020/220661.pdf",
        "Consumer Protection (E-Commerce) Rules, 2020 (Gazette)",
        2,
        "n/a",
        "rules",
    ),
    Item(
        "pib_dark_patterns_2023",
        "https://pib.gov.in/PressReleasePage.aspx?PRID=1983994",
        "PIB: CCPA Guidelines for Prevention and Regulation of Dark Patterns, 2023",
        2,
        "n/a",
        "press_release",
    ),
]
