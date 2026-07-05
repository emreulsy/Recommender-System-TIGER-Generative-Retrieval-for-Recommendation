"""
preprocess.py, Data preprocessing

Steps:
  1. Load reviews (interactions) and item metadata.
  2. Merge on item id (asin) to keep only items with metadata.
  3. Iterative 5-core filtering until convergence.
  4. Build chronologically sorted interaction sequences per user.
  5. Truncate sequences to MAX_SEQ_LEN.
  6. Leave-one-out split:
       train  = all items except last two
       val    = second-to-last item
       test   = last item
  7. Save sequences.pkl and item_map.pkl.
  
"""

import os
import gzip
import json
import pickle
from collections import defaultdict

import pandas as pd
from tqdm import tqdm

import config


# ---------------------------------------------------------------------------
# 1. Loaders
# ---------------------------------------------------------------------------

def load_reviews(path: str) -> pd.DataFrame:
    """
    Load the JSONL.gz file (reviews).
    user_id, parent_asin (item id), timestamp, rating.
    """
    print(f"Loading reviews from {path} ...")
    records = []
    # Support both plain .jsonl and .jsonl.gz
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in tqdm(f, desc="  reviews"):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            user  = obj.get("user_id") or obj.get("reviewerID")
            item  = obj.get("parent_asin") or obj.get("asin")
            ts    = obj.get("timestamp") or obj.get("unixReviewTime", 0)
            rating = obj.get("rating") or obj.get("overall", 1.0)

            if user and item:
                records.append({"user_id": user, "asin": item,
                                 "timestamp": int(ts), "rating": float(rating)})

    df = pd.DataFrame(records)
    print(f"  → {len(df):,} raw interactions, "
          f"{df['user_id'].nunique():,} users, "
          f"{df['asin'].nunique():,} items")
    return df


def load_metadata(path: str) -> pd.DataFrame:
    """
    Load item metadata JSONL.gz.
    We extract: asin, title, categories, brand, description.
    
    """
    print(f"Loading metadata from {path} ...")
    records = []
    # Support both plain .jsonl and .jsonl.gz
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in tqdm(f, desc="  metadata"):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            asin  = obj.get("parent_asin") or obj.get("asin", "")
            title = obj.get("title", "")

            # categories can be a list-of-lists or a flat list
            cats = obj.get("categories", [])
            if cats and isinstance(cats[0], list):
                cats = [c for sub in cats for c in sub]   # flatten
            categories = ", ".join(cats)

            brand = obj.get("brand", "") or obj.get("store", "")

            # description may be a list or a string
            desc = obj.get("description", "")
            if isinstance(desc, list):
                desc = " ".join(desc)

            if asin:
                records.append({
                    "asin": asin,
                    "title": title,
                    "categories": categories,
                    "brand": brand,
                    "description": desc,
                })

    df = pd.DataFrame(records).drop_duplicates(subset="asin")
    print(f"  → {len(df):,} items with metadata")
    return df


# ---------------------------------------------------------------------------
# 2. 5-core filtering
# ---------------------------------------------------------------------------

def five_core_filter(df: pd.DataFrame,
                     min_interactions: int = config.MIN_INTERACTIONS
                     ) -> pd.DataFrame:
    """
    Iteratively remove users and items with fewer than *min_interactions*
    
    """
    print("Applying 5-core filtering ...")
    iteration = 0
    while True:
        iteration += 1
        n_before = len(df)

        # Remove items with too few interactions
        item_counts = df["asin"].value_counts()
        valid_items = item_counts[item_counts >= min_interactions].index
        df = df[df["asin"].isin(valid_items)]

        # Remove users with too few interactions
        user_counts = df["user_id"].value_counts()
        valid_users = user_counts[user_counts >= min_interactions].index
        df = df[df["user_id"].isin(valid_users)]

        n_after = len(df)
        print(f"  Iteration {iteration}: {n_before:,} → {n_after:,} interactions "
              f"({df['user_id'].nunique():,} users, {df['asin'].nunique():,} items)")

        if n_before == n_after:
            break   # converged

    return df


# ---------------------------------------------------------------------------
# 3. Sequence building
# ---------------------------------------------------------------------------

def build_sequences(df: pd.DataFrame,
                    max_len: int = config.MAX_SEQ_LEN
                    ) -> dict[str, list[str]]:
    """
    Sorts interactions by timestamp
    
    """
    print("Building user sequences ...")
    df_sorted = df.sort_values(["user_id", "timestamp"])
    sequences: dict[str, list[str]] = {}
    for user_id, group in tqdm(df_sorted.groupby("user_id"), desc="  users"):
        items = group["asin"].tolist()
        sequences[user_id] = items[-max_len:]   # keep most recent
    print(f"  → {len(sequences):,} sequences built")
    return sequences


# ---------------------------------------------------------------------------
# 4. Integer item mapping
# ---------------------------------------------------------------------------

def build_item_map(sequences: dict[str, list[str]]
                   ) -> tuple[dict[str, int], dict[int, str]]:
    """
    Assign a contiguous integer id (starting from 0) to every unique item

    """
    asins = sorted({item for seq in sequences.values() for item in seq})
    item2id = {asin: idx for idx, asin in enumerate(asins)}
    id2item = {idx: asin for asin, idx in item2id.items()}
    return item2id, id2item


# ---------------------------------------------------------------------------
# 5. Train / Val / Test split  (leave-one-out)
# ---------------------------------------------------------------------------

def split_sequences(sequences: dict[str, list[str]],
                    item2id: dict[str, int]
                    ) -> tuple[dict, dict, dict, dict]:
    """
    Leave-one-out split:
      train  = all items except last two  
      val    = second-to-last item        
      test   = last item                  

    Users with fewer than 3 items are dropped (can't form all three splits).

    """
    print("Splitting sequences (leave-one-out) ...")
    train_seqs:   dict[str, list[int]] = {}
    val_targets:  dict[str, int]       = {}
    test_targets: dict[str, int]       = {}
    full_seqs:    dict[str, list[int]] = {}
    skipped = 0

    for user, items in sequences.items():
        int_items = [item2id[it] for it in items]
        if len(int_items) < 3:
            skipped += 1
            continue
        train_seqs[user]   = int_items[:-2]
        val_targets[user]  = int_items[-2]
        test_targets[user] = int_items[-1]
        full_seqs[user]    = int_items

    print(f"  → {len(train_seqs):,} users kept  |  {skipped} dropped (< 3 items)")
    return train_seqs, val_targets, test_targets, full_seqs


# ---------------------------------------------------------------------------
# 6. Content text per item  (for embedding step)
# ---------------------------------------------------------------------------

def build_item_texts(metadata_df: pd.DataFrame,
                     item2id: dict[str, int]
                     ) -> dict[int, str]:
    """
    For each item in item2id, concatenate its textual fields into 
    a single string that will be fed to the sentence encoder.

    """
    print("Building item text descriptions ...")
    asin_set = set(item2id.keys())
    meta = metadata_df[metadata_df["asin"].isin(asin_set)].set_index("asin")

    item_texts: dict[int, str] = {}
    missing = 0
    for asin, int_id in item2id.items():
        if asin not in meta.index:
            # Fallback: use the ASIN itself so the item still gets an embedding
            item_texts[int_id] = asin
            missing += 1
            continue

        row = meta.loc[asin]
        parts = []
        if row["title"]:
            parts.append(f"Title: {row['title']}")
        if row["brand"]:
            parts.append(f"Brand: {row['brand']}")
        if row["categories"]:
            parts.append(f"Categories: {row['categories']}")
        if row["description"]:
            # Truncate very long descriptions to avoid token limit issues
            desc = str(row["description"])[:512]
            parts.append(f"Description: {desc}")

        item_texts[int_id] = " | ".join(parts) if parts else asin

    if missing:
        print(f"  ⚠ {missing} items had no metadata — using ASIN as text fallback")
    print(f"  → {len(item_texts):,} item texts ready")
    return item_texts


# ---------------------------------------------------------------------------
# 7. Statistics helper
# ---------------------------------------------------------------------------

def print_stats(sequences: dict, train_seqs: dict, item2id: dict) -> None:
    seq_lens = [len(v) for v in train_seqs.values()]
    print("\n=== Dataset Statistics ===")
    print(f"  Users          : {len(item2id):>8,}")   # typo intentional below
    print(f"  Users (seqs)   : {len(train_seqs):>8,}")
    print(f"  Items          : {len(item2id):>8,}")
    print(f"  Seq len  min   : {min(seq_lens):>8}")
    print(f"  Seq len  mean  : {sum(seq_lens)/len(seq_lens):>8.1f}")
    print(f"  Seq len  max   : {max(seq_lens):>8}")
    print("==========================\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(config.DATA_DIR,  exist_ok=True)
    os.makedirs(config.EMB_DIR,   exist_ok=True)
    os.makedirs(config.CKPT_DIR,  exist_ok=True)

    # 1. Load raw data
    reviews_df  = load_reviews(config.REVIEWS_FILE)
    metadata_df = load_metadata(config.METADATA_FILE)

    # 2. Keep only items that have metadata
    valid_asins = set(metadata_df["asin"])
    before = len(reviews_df)
    reviews_df = reviews_df[reviews_df["asin"].isin(valid_asins)]
    print(f"Dropped {before - len(reviews_df):,} interactions for items without metadata")

    # 3. 5-core filtering
    reviews_df = five_core_filter(reviews_df)

    # 4. Build sequences
    sequences = build_sequences(reviews_df)

    # 5. Integer item map
    item2id, id2item = build_item_map(sequences)

    # 6. Train/val/test split
    train_seqs, val_targets, test_targets, full_seqs = split_sequences(
        sequences, item2id
    )

    # 7. Item texts (for embedding step)
    item_texts = build_item_texts(metadata_df, item2id)

    # 8. Print stats
    print_stats(sequences, train_seqs, item2id)

    # 9. Save everything
    data_bundle = {
        "train_seqs"  : train_seqs,
        "val_targets" : val_targets,
        "test_targets": test_targets,
        "full_seqs"   : full_seqs,
        "item_texts"  : item_texts,
        "id2item"     : id2item,
    }
    with open(config.SEQUENCES_FILE, "wb") as f:
        pickle.dump(data_bundle, f)
    with open(config.ITEM_MAP_FILE, "wb") as f:
        pickle.dump({"item2id": item2id, "id2item": id2item}, f)

    print(f"! Saved sequences → {config.SEQUENCES_FILE}")
    print(f"! Saved item map  → {config.ITEM_MAP_FILE}")


if __name__ == "__main__":
    main()
