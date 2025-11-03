import re

_greet_pattern = re.compile(r"\b(hi|hii+|hello|hey|yo|hiya|sup)\b", re.I)
_defn_pattern = re.compile(r"\b(what is|who is|define|definition of|meaning of)\b", re.I)
_gk_pattern = re.compile(r"\b(when|where|why|how many|how much|capital of|population of|who invented|who wrote)\b", re.I)


def is_greeting(text: str) -> bool:
    return bool(_greet_pattern.search(text or ""))


def is_definition_query(text: str) -> bool:
    return bool(_defn_pattern.search(text or ""))


def is_general_knowledge(text: str) -> bool:
    return bool(_gk_pattern.search(text or ""))
