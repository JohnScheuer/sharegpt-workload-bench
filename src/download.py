"""
Download and parse ShareGPT dataset.
Uses the cleaned version from: https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered
"""
import os
import json
import requests
import numpy as np


SHAREGPT_URL = "https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json"
DATA_PATH    = "data/sharegpt.json"


def download_sharegpt():
    if os.path.exists(DATA_PATH):
        print(f"  ShareGPT already downloaded: {DATA_PATH}")
        return

    print(f"  Downloading ShareGPT dataset...")
    os.makedirs("data", exist_ok=True)
    r = requests.get(SHAREGPT_URL, stream=True)
    r.raise_for_status()

    with open(DATA_PATH, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)

    print(f"  Saved: {DATA_PATH}")


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for English."""
    return max(1, len(text) // 4)


def parse_sharegpt(max_convos: int = 5000) -> list:
    """
    Parse ShareGPT conversations into (prompt_tokens, output_tokens) pairs.
    Each user-assistant turn becomes one pair.
    """
    download_sharegpt()

    with open(DATA_PATH, "r") as f:
        data = json.load(f)

    pairs = []
    for convo in data[:max_convos]:
        turns = convo.get("conversations", [])
        for i in range(0, len(turns) - 1, 2):
            if turns[i].get("from") == "human" and i + 1 < len(turns):
                prompt = turns[i].get("value", "")
                output = turns[i + 1].get("value", "")

                p_tok = _estimate_tokens(prompt)
                o_tok = _estimate_tokens(output)

                if p_tok >= 4 and o_tok >= 4:
                    pairs.append((p_tok, o_tok))

    return pairs
