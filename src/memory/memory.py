from collections import deque
from typing import Deque, List, Dict

class ConversationMemoryBuffer:
    """Simple FIFO memory buffer storing the last N turns (user+assistant messages)."""
    def __init__(self, max_turns: int = 4):
        self.max_turns = max_turns
        self.messages: Deque[Dict[str, str]] = deque()

    def reset(self):
        self.messages.clear()

    def add_user(self, content: str):
        self._add({"role": "user", "content": content})

    def add_assistant(self, content: str):
        self._add({"role": "assistant", "content": content})

    def _add(self, msg: Dict[str, str]):
        self.messages.append(msg)
        # Keep only the last N user+assistant turns (2 * N messages max)
        while self.turn_count() > self.max_turns:
            # Remove oldest two messages (one turn)
            self._pop_oldest_turn()

    def _pop_oldest_turn(self):
        # Pop until an assistant message is removed, assuming turns are user->assistant pairs
        # If data is irregular, just pop one
        if not self.messages:
            return
        first = self.messages.popleft()
        if first.get("role") == "assistant":
            return
        # remove the paired assistant message if present
        if self.messages and self.messages[0].get("role") == "assistant":
            self.messages.popleft()

    def turn_count(self) -> int:
        # Count assistant messages as turns (assuming user->assistant pairs)
        return sum(1 for m in self.messages if m.get("role") == "assistant")

    def get_messages(self) -> List[Dict[str, str]]:
        return list(self.messages)
