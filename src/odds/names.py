import re
import unicodedata


def normalize_name(name: str) -> str:
    decomposed = unicodedata.normalize("NFKD", str(name))
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    cleaned = re.sub(r"[^a-z0-9]+", " ", stripped.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def names_agree(a1: str, a2: str, b1: str, b2: str) -> bool:
    return {normalize_name(a1), normalize_name(a2)} == {normalize_name(b1), normalize_name(b2)}
