from typing import List
from datasets import load_dataset
from src.utils.text_cleaning import clean_text


def load_daily_dialog() -> List[List[str]]:
    ds = load_dataset("daily_dialog")
    convs: List[List[str]] = []
    for split in ["train", "validation", "test"]:
        for row in ds[split]:
            dialog = [clean_text(x) for x in row.get("dialog", []) if isinstance(x, str) and x.strip()]
            if len(dialog) >= 2:
                convs.append(dialog)
    return convs


def load_empathetic_dialogues() -> List[List[str]]:
    ds = load_dataset("empathetic_dialogues")
    # Group by conversation_id preserving order
    by_conv = {}
    for split in ["train", "validation", "test"]:
        for idx, row in enumerate(ds[split]):
            cid = row.get("conversation_id")
            utt = row.get("utterance")
            if cid is None or not isinstance(utt, str):
                continue
            by_conv.setdefault(cid, []).append((idx, clean_text(utt)))
    convs: List[List[str]] = []
    for cid, items in by_conv.items():
        # items already roughly in order; sort by the original index as a fallback
        items.sort(key=lambda t: t[0])
        seq = [u for _, u in items if u]
        if len(seq) >= 2:
            convs.append(seq)
    return convs
