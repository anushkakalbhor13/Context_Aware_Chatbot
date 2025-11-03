import functools
import json
import re
from typing import Optional
import requests

USER_AGENT = "simple-chatbot/1.0"
WIKI_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/{}"
WIKI_SEARCH = "https://en.wikipedia.org/w/api.php"

_AMBIGUOUS_CODE_TITLES = {
    "java": "Java (programming language)",
    "python": "Python (programming language)",
    "go": "Go (programming language)",
    "rust": "Rust (programming language)",
    "ruby": "Ruby (programming language)",
    "swift": "Swift (programming language)",
    "scala": "Scala (programming language)",
    "kotlin": "Kotlin (programming language)",
    "perl": "Perl",  # programming language primary
    "c": "C (programming language)",
    "c++": "C++",
    "c#": "C Sharp (programming language)",
}


def _title_from_query(q: str) -> str:
    q = q.strip()
    # strip leading phrases like "what is", "who is", etc.
    q = re.sub(r"^(what|who)\s+is\s+", "", q, flags=re.I)
    q = re.sub(r"^(define|definition of|meaning of)\s+", "", q, flags=re.I)
    q = q.strip().rstrip("? .")
    # Prefer programming language pages for common ambiguous tech terms
    key = q.lower()
    if key in _AMBIGUOUS_CODE_TITLES:
        return _AMBIGUOUS_CODE_TITLES[key]
    return q


def _search_title(query: str) -> Optional[str]:
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": 5,
        "format": "json",
    }
    r = requests.get(WIKI_SEARCH, params=params, headers={"User-Agent": USER_AGENT}, timeout=10)
    if r.status_code != 200:
        return None
    data = r.json()
    hits = data.get("query", {}).get("search", [])
    if not hits:
        return None
    # Prefer programming language pages if present
    for h in hits:
        title = (h.get("title") or "").lower()
        snippet = (h.get("snippet") or "").lower()
        if "(programming language)" in title or "programming language" in snippet:
            return h.get("title")
    return hits[0].get("title")


def get_wikipedia_summary(query: str) -> Optional[str]:
    cand = _title_from_query(query)
    title = cand or _search_title(query)
    if not title:
        title = _search_title(query)
    if not title:
        return None
    url = WIKI_SUMMARY.format(requests.utils.quote(title))
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=10)
    if r.status_code != 200:
        return None
    data = r.json()
    # prefer extract, fall back to description
    text = data.get("extract") or data.get("description")
    if not text:
        return None
    # Keep first 2 sentences for simplicity
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(sentences[:2]).strip()
