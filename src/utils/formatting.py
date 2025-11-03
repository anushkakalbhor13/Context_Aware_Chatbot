from typing import List, Dict
from .constants import USER_TOKEN, ASSISTANT_TOKEN, EOT_TOKEN


def format_dialog(messages: List[Dict[str, str]]) -> str:
    """Format messages as: <|role|> text <|eot|> ..."""
    parts = []
    for m in messages:
        role = m.get("role", "user")
        role_tok = USER_TOKEN if role == "user" else ASSISTANT_TOKEN
        text = m.get("content", "").strip()
        parts.append(f"{role_tok} {text} {EOT_TOKEN}")
    return " ".join(parts).strip()


def format_prompt_for_assistant(messages: List[Dict[str, str]]) -> str:
    """Return the prompt ending with assistant token to signal generation start."""
    return f"{format_dialog(messages)} {ASSISTANT_TOKEN}"
