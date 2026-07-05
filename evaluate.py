"""
evaluate.py — Constrained beam search and full test-set evaluation.

After generating L+1 tokens we look up the tuple in tok2item.
if it maps to a real item it is a valid candidate, otherwise it is an invalid generation.

"""

import math
import pickle
from typing import Dict, List, Optional, Tuple

import torch

import config
from transformer import TIGERTransformer


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def recall_at_k(target: int, predictions: List[int], k: int) -> float:
    """1 if target is in the top-k predictions, else 0."""
    return float(target in predictions[:k])


def ndcg_at_k(target: int, predictions: List[int], k: int) -> float:
    """Normalised Discounted Cumulative Gain @k (binary relevance)."""
    preds_k = predictions[:k]
    if target not in preds_k:
        return 0.0
    rank = preds_k.index(target) + 1    # 1-indexed
    return 1.0 / math.log2(rank + 1)


# ---------------------------------------------------------------------------
# Constrained beam search
# ---------------------------------------------------------------------------

# Pre-compute valid token ranges per decoding step
def _level_token_range(step: int) -> Tuple[int, int]:
    """
    Return the [lo, hi) token range valid at decoder step `step`.
      step 0..L-1 → level-l codebook tokens
      step L      → suffix tokens
    """
    L  = config.RQVAE_NUM_LEVELS
    K  = config.RQVAE_CODEBOOK_SIZE
    S  = config.RQVAE_MAX_SUFFIX
    sp = config.SPECIAL_TOKENS

    if step < L:
        lo = sp + step * K
        hi = lo + K
    else:
        lo = sp + L * K
        hi = lo + S
    return lo, hi


@torch.no_grad()
def constrained_beam_search(
    model       : TIGERTransformer,
    enc_input   : torch.Tensor,     # [1, enc_seq_len]
    enc_pad_mask: torch.Tensor,     # [1, enc_seq_len]
    tok2item    : Dict[Tuple, int],
    beam_size   : int = config.BEAM_SIZE,
    device      : torch.device = torch.device("cpu"),
) -> Tuple[List[Tuple[int, float]], int]:

    # Generate next-item candidates for a single user.

    model.eval()

    # Encode the history once
    memory = model.encode(enc_input, enc_pad_mask)    # [1, enc_len, d]

    dec_len = config.decoder_seq_len()                # L + 1

    # Beam state: list of (log_prob, token_sequence_so_far)
    beams: List[Tuple[float, List[int]]] = [(0.0, [config.BOS_TOKEN])]

    for step in range(dec_len):
        lo, hi = _level_token_range(step)
        new_beams: List[Tuple[float, List[int]]] = []

        for log_prob, toks in beams:
            # Decode current token sequence
            dec_in  = torch.tensor([toks], dtype=torch.long, device=device)   # [1, step+1]
            logits  = model.decode(dec_in, memory, enc_pad_mask)               # [1, step+1, V]
            next_lp = torch.log_softmax(logits[0, -1, :], dim=-1)             # [V]

            # Restrict to valid tokens for this step
            valid_lp = next_lp[lo:hi]                                          # [range_size]

            # Top-beam candidates from this level's range
            top_vals, top_idxs = valid_lp.topk(
                min(beam_size, hi - lo), dim=-1
            )
            for val, rel_idx in zip(top_vals.tolist(), top_idxs.tolist()):
                token = lo + rel_idx
                new_beams.append((log_prob + val, toks + [token]))

        # Keep top beam_size beams
        new_beams.sort(key=lambda x: x[0], reverse=True)
        beams = new_beams[:beam_size]

    # Resolve beams to items
    candidates: List[Tuple[int, float]] = []
    n_invalid = 0

    for log_prob, toks in beams:
        tok_tuple = tuple(toks[1:])   # strip BOS
        item_id   = tok2item.get(tok_tuple)
        if item_id is not None:
            candidates.append((item_id, log_prob))
        else:
            n_invalid += 1

    # Sort by log prob descending (already sorted, but be explicit)
    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates, n_invalid


# ---------------------------------------------------------------------------
# Full test-set evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(
    model      : TIGERTransformer,
    bundle     : dict,
    tok2item   : Dict[Tuple, int],
    semantic_ids: Dict[int, Tuple],
    device     : torch.device,
    split      : str = "test",        # "val" or "test"
    beam_size  : int = config.BEAM_SIZE,
    k_list     : List[int] = config.EVAL_K,
    max_users  : Optional[int] = None,
) -> Dict[str, float]:

    # Full ranking evaluation (all items in beam-generated candidates).

    model.eval()

    train_seqs   = bundle["train_seqs"]
    val_targets  = bundle["val_targets"]
    test_targets = bundle["test_targets"]

    targets = val_targets if split == "val" else test_targets

    hits        = {k: 0 for k in k_list}
    ndcg_scores = {k: 0.0 for k in k_list}
    total        = 0
    total_invalid = 0

    from transformer import TIGERDataset
    from torch.utils.data import DataLoader

    # Build dataset for this split
    ds = TIGERDataset(
        train_seqs, targets, semantic_ids,
        mode=split,
        val_targets=(val_targets if split == "test" else None),
    )

    # Cap test evaluation — full ranking over all users takes hours on a 1650
    MAX_TEST_USERS = 5000
    if max_users is None:
        max_users = MAX_TEST_USERS

    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    print(f"  Evaluating up to {max_users:,} users (beam_size={beam_size}) ...")
    for enc_input, _dec_input, dec_target, enc_pad_mask in loader:
        enc_input    = enc_input.to(device)
        enc_pad_mask = enc_pad_mask.to(device)

        candidates, n_invalid = constrained_beam_search(
            model, enc_input, enc_pad_mask, tok2item, beam_size, device
        )
        total_invalid += n_invalid

        target_toks = tuple(dec_target[0].tolist())
        target_item = tok2item.get(target_toks)

        if target_item is None:
            total += 1
            continue

        pred_items = [item for item, _ in candidates]
        for k in k_list:
            hits[k]        += recall_at_k(target_item, pred_items, k)
            ndcg_scores[k] += ndcg_at_k(target_item, pred_items, k)
        total += 1

        if total % 500 == 0:
            print(f"    ... {total}/{max_users} users done", flush=True)

        if max_users and total >= max_users:
            break

    metrics = {}
    for k in k_list:
        metrics[f"Recall@{k}"] = hits[k]        / max(total, 1)
        metrics[f"NDCG@{k}"]   = ndcg_scores[k] / max(total, 1)

    invalid_rate = total_invalid / max(total * beam_size, 1)
    metrics["invalid_rate"] = invalid_rate

    print(f"\n=== Evaluation results ({split}) ===")
    for k in k_list:
        print(f"  Recall@{k:2d} = {metrics[f'Recall@{k}']:.4f}")
        print(f"  NDCG@{k:2d}   = {metrics[f'NDCG@{k}']:.4f}")
    print(f"  Invalid generation rate = {invalid_rate*100:.2f}%")
    print(f"  Users evaluated         = {total}")
    print("=" * 35)

    return metrics


# ---------------------------------------------------------------------------
# Main (standalone evaluation run)
# ---------------------------------------------------------------------------

def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    with open(config.SEQUENCES_FILE, "rb") as f:
        bundle = pickle.load(f)
    with open(config.SEMANTIC_ID_FILE, "rb") as f:
        sem = pickle.load(f)

    semantic_ids = sem["semantic_ids"]
    tok2item     = sem["tok2item"]

    # Load trained model
    if not os.path.exists(config.TRANSFORMER_CKPT):
        raise FileNotFoundError("No transformer checkpoint found. Run train_transformer.py first.")

    model = TIGERTransformer().to(device)
    ckpt  = torch.load(config.TRANSFORMER_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    print(f"Loaded transformer from epoch {ckpt['epoch']}")

    # Evaluate on test set
    evaluate(model, bundle, tok2item, semantic_ids, device, split="test")


if __name__ == "__main__":
    import os
    main()
