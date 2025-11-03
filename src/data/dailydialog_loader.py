import os
import zipfile
from typing import List
from urllib.request import urlretrieve

from src.utils.text_cleaning import clean_text

_DD_URL = "http://yanran.li/files/ijcnlp_dailydialog.zip"


def _ensure_download(dest_zip: str):
    if os.path.exists(dest_zip):
        return
    os.makedirs(os.path.dirname(dest_zip), exist_ok=True)
    urlretrieve(_DD_URL, dest_zip)


def load_dailydialog(root_dir: str = "data/raw/dailydialog") -> List[List[str]]:
    os.makedirs(root_dir, exist_ok=True)
    zip_path = os.path.join(os.path.dirname(root_dir), "dailydialog.zip")
    _ensure_download(zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        # Extract only if not already
        if not any(os.path.exists(os.path.join(root_dir, m)) for m in members if m.endswith("dialogues_text.txt")):
            zf.extractall(root_dir)
    # Find dialogues file
    dd_dir = os.path.join(root_dir, "ijcnlp_dailydialog")
    txt_path = os.path.join(dd_dir, "dialogues_text.txt")
    if not os.path.exists(txt_path):
        # Try alternate structure
        for root, _, files in os.walk(root_dir):
            if "dialogues_text.txt" in files:
                txt_path = os.path.join(root, "dialogues_text.txt")
                break
    if not os.path.exists(txt_path):
        raise FileNotFoundError("dialogues_text.txt not found after extracting DailyDialog")

    conversations: List[List[str]] = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = [clean_text(p) for p in line.strip().split("__eou__")]
            parts = [p for p in parts if p]
            if len(parts) >= 2:
                conversations.append(parts)
    return conversations
