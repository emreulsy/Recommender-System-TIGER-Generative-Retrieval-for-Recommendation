"""
embeddings.py, Encode item text descriptions with a sentence encoder.

Loads item_texts from sequences.pkl, runs them through MiniLM 
and saves a FloatTensor to item_embeddings.pt.

"""

import os
import pickle

import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

import config


def load_item_texts() -> dict[int, str]:
    if not os.path.exists(config.SEQUENCES_FILE):
        raise FileNotFoundError(
            f"sequences.pkl not found at {config.SEQUENCES_FILE}.\n")
    with open(config.SEQUENCES_FILE, "rb") as f:
        bundle = pickle.load(f)
    return bundle["item_texts"]   # {int_id: str}


def encode_items(item_texts: dict[int, str]) -> torch.Tensor:

    # Encode all items with the sentence model.

    n_items = len(item_texts)
    # Sort by int_id so the tensor index == int_id
    sorted_ids   = sorted(item_texts.keys())
    sorted_texts = [item_texts[i] for i in sorted_ids]

    print(f"Loading sentence encoder: {config.SENTENCE_MODEL} ...")
    # Prefer GPU for encoding if available; otherwise CPU is fine for MiniLM
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = SentenceTransformer(config.SENTENCE_MODEL, device=device)

    print(f"Encoding {n_items:,} items in batches of {config.EMBED_BATCH_SIZE} ...")
    embeddings = model.encode(
        sorted_texts,
        batch_size=config.EMBED_BATCH_SIZE,
        show_progress_bar=True,
        convert_to_tensor=True,
        normalize_embeddings=False,
    )                           # shape [N, D] on 'device'

    embeddings = embeddings.float().cpu()

    # Sanity check: row index must equal int_id
    assert sorted_ids == list(range(n_items)), (
        "int_ids are not contiguous starting from 0 — check item_map."
    )
    print(f"  → Embedding matrix: {tuple(embeddings.shape)}")
    return embeddings


def save_embeddings(embeddings: torch.Tensor) -> None:
    os.makedirs(config.EMB_DIR, exist_ok=True)
    torch.save(embeddings, config.EMBEDDINGS_FILE)
    print(f"! Saved embeddings → {config.EMBEDDINGS_FILE}")


def load_embeddings() -> torch.Tensor:
    # Load cached embeddings from disk (used by train_rqvae.py).
    if not os.path.exists(config.EMBEDDINGS_FILE):
        raise FileNotFoundError(
            f"Embeddings not found at {config.EMBEDDINGS_FILE}.\n")
    emb = torch.load(config.EMBEDDINGS_FILE, weights_only=True)
    print(f"Loaded embeddings: {tuple(emb.shape)}")
    return emb


def main() -> None:
    if os.path.exists(config.EMBEDDINGS_FILE):
        size_mb = os.path.getsize(config.EMBEDDINGS_FILE) / 1e6
        print(f"! Embeddings already cached ({size_mb:.1f} MB) — skipping.")
        print(f"  Delete {config.EMBEDDINGS_FILE} to force re-encoding.")
        return

    item_texts = load_item_texts()
    embeddings = encode_items(item_texts)
    save_embeddings(embeddings)


if __name__ == "__main__":
    main()
