import re

from ..taxonomy import Language

HINGLISH_TOKENS = frozenset(
    [
        "hai",
        "hain",
        "ka",
        "ki",
        "ke",
        "ko",
        "se",
        "kya",
        "karo",
        "chahiye",
        "milega",
        "nahi",
        "bhi",
        "aur",
        "aap",
        "aapka",
        "mera",
        "mujhe",
        "kuch",
        "bahut",
        "ho",
        "gaya",
        "karna",
        "jayega",
        "dena",
        "jaldi",
        "kaise",
        "kab",
        "wala",
        "wali",
        "wale",
    ]
)


def detect(text: str) -> Language:
    sample = text[:2000]
    if not sample:
        return Language.en
    dev = sum(1 for c in sample if 0x0900 <= ord(c) <= 0x097F)
    if dev / len(sample) > 0.05:
        return Language.hi
    tokens = re.findall(r"\b\w+\b", sample.lower())
    if not tokens:
        return Language.en
    if sum(1 for t in tokens if t in HINGLISH_TOKENS) / len(tokens) > 0.03:
        return Language.hinglish
    return Language.en
