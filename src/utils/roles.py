from typing import List, Dict

def assign_roles_for_context(context: List[str]) -> List[Dict[str, str]]:
    """
    Given a list of past utterances (unknown speakers), assume the last one is the user
    and alternate backwards. Return list of message dicts in original order.
    """
    n = len(context)
    messages: List[Dict[str, str]] = []
    for i, utt in enumerate(context):
        # parity relative to last item
        dist_from_last = (n - 1) - i
        role = "user" if (dist_from_last % 2 == 0) else "assistant"
        messages.append({"role": role, "content": utt})
    return messages
