import json
import os
import random
from typing import Dict, List, Tuple

from src.utils.text_cleaning import clean_text

SEP = " +++$+++ "


def _read_lines(path: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    with open(path, "r", encoding="iso-8859-1") as f:
        for line in f:
            parts = line.rstrip("\n").split(SEP)
            if len(parts) >= 5:
                line_id = parts[0].strip()
                text = parts[4].strip()
                mapping[line_id] = clean_text(text)
    return mapping


def _read_conversations(path: str) -> List[List[str]]:
    conversations: List[List[str]] = []
    with open(path, "r", encoding="iso-8859-1") as f:
        for line in f:
            parts = line.rstrip("\n").split(SEP)
            if len(parts) >= 4:
                raw_ids = parts[3]
                # raw like: [ 'L198', 'L199', ... ]
                ids = [tok.strip().strip("' ") for tok in raw_ids.strip("[]").split(",") if tok.strip()]
                conversations.append(ids)
    return conversations


def load_conversations(cornell_root: str) -> List[List[str]]:
    """Return a list of conversations as lists of utterance strings."""
    lines_path = os.path.join(cornell_root, "movie_lines.txt")
    convs_path = os.path.join(cornell_root, "movie_conversations.txt")
    if not (os.path.exists(lines_path) and os.path.exists(convs_path)):
        raise FileNotFoundError(
            f"Expected files not found: {lines_path}, {convs_path}. Place the Cornell corpus under {cornell_root}."
        )
    id2line = _read_lines(lines_path)
    conv_ids = _read_conversations(convs_path)
    conversations: List[List[str]] = []
    for ids in conv_ids:
        utterances = [id2line[i] for i in ids if i in id2line]
        # Filter empty utterances
        utterances = [u for u in utterances if u]
        if len(utterances) >= 2:
            conversations.append(utterances)
    return conversations


def build_examples(conversations: List[List[str]], context_turns: int = 4) -> List[Dict]:
    """Create context-response training examples with a sliding window of N previous utterances."""
    examples: List[Dict] = []
    for conv in conversations:
        for i in range(1, len(conv)):
            start = max(0, i - context_turns)
            context = conv[start:i]
            response = conv[i]
            if context and response:
                examples.append({"context": context, "response": response})
    return examples


def split_save_examples(examples: List[Dict], out_dir: str, seed: int = 42) -> Tuple[str, str, str]:
    os.makedirs(out_dir, exist_ok=True)
    rnd = random.Random(seed)
    rnd.shuffle(examples)
    n = len(examples)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    train, val, test = examples[:n_train], examples[n_train:n_train+n_val], examples[n_train+n_val:]

    def write_jsonl(path: str, rows: List[Dict]):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    train_p = os.path.join(out_dir, "train.jsonl")
    val_p = os.path.join(out_dir, "val.jsonl")
    test_p = os.path.join(out_dir, "test.jsonl")
    write_jsonl(train_p, train)
    write_jsonl(val_p, val)
    write_jsonl(test_p, test)
    return train_p, val_p, test_p
