import re

def clean_text(s: str) -> str:
    s = s.strip().lower()
    # Remove speaker tags like "L1045" remnants and extraneous brackets
    s = re.sub(r"\[[^\]]*\]", " ", s)
    # Remove punctuation except basic sentence separators
    s = re.sub(r"[^a-z0-9\s'.,?!]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s
