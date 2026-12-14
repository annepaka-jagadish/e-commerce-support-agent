from .clean import clean
from .html import extract_html
from .language import detect
from .statutes import extract_act, extract_rbi

__all__ = ["clean", "detect", "extract_act", "extract_html", "extract_rbi"]
