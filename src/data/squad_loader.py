import os
import json
from typing import List
from urllib.request import urlretrieve

from src.utils.text_cleaning import clean_text

_SQUAD_TRAIN = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json"
_SQUAD_DEV = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"


def _ensure_download(path: str, url: str):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    urlretrieve(url, path)


def load_squad(root_dir: str = "data/raw/squad") -> List[List[str]]:
    os.makedirs(root_dir, exist_ok=True)
    train_json = os.path.join(root_dir, "train-v1.1.json")
    dev_json = os.path.join(root_dir, "dev-v1.1.json")
    _ensure_download(train_json, _SQUAD_TRAIN)
    _ensure_download(dev_json, _SQUAD_DEV)

    conversations: List[List[str]] = []

    def parse(path: str):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for article in data.get("data", []):
            for para in article.get("paragraphs", []):
                for qa in para.get("qas", []):
                    q = clean_text(qa.get("question", "").strip())
                    ans_list = qa.get("answers", [])
                    if not q or not ans_list:
                        continue
                    a = clean_text(ans_list[0].get("text", "").strip())
                    if q and a:
                        # Represent as a 2-turn conversation: user question, assistant answer
                        conversations.append([q, a])

    parse(train_json)
    parse(dev_json)
    return conversations
