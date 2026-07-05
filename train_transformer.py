"""
train_transformer.py, Train the TIGER Encoder-Decoder Transformer.

"""

import os
import math
import pickle
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import random

import config
from transformer import TIGERDataset, TIGERTransformer
from evaluate import ndcg_at_k, recall_at_k, constrained_beam_search


# ---------------------------------------------------------------------------
# Learning-rate schedule: linear warmup then cosine decay
# ---------------------------------------------------------------------------

class WarmupCosineScheduler(torch.optim.lr_scheduler.LambdaLR):
    def __init__(self, optimizer, warmup_steps: int, total_steps: int):
        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step) / max(1, warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
        super().__init__(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data() -> Tuple[dict, dict]:
    if not os.path.exists(config.SEQUENCES_FILE):
        raise FileNotFoundError("Run preprocess.py first.")
    if not os.path.exists(config.SEMANTIC_ID_FILE):
        raise FileNotFoundError("Run train_rqvae.py first.")
    with open(config.SEQUENCES_FILE, "rb") as f:
        bundle = pickle.load(f)
    with open(config.SEMANTIC_ID_FILE, "rb") as f:
        sem = pickle.load(f)
    return bundle, sem


def maybe_subsample(dataset, max_examples: int, seed: int = 42):
    """If dataset is larger than max_examples, randomly subsample it."""
    if len(dataset) <= max_examples:
        return dataset
    rng = random.Random(seed)
    indices = rng.sample(range(len(dataset)), max_examples)
    return Subset(dataset, indices)


# ---------------------------------------------------------------------------
# Validation (fast subset)
# ---------------------------------------------------------------------------

@torch.no_grad()
def validate(
    model      : TIGERTransformer,
    val_loader : DataLoader,
    tok2item   : Dict[Tuple, int],
    device     : torch.device,
    beam_size  : int = config.BEAM_SIZE,
    k_list     : List[int] = config.EVAL_K,
    max_users  : int = 500,
) -> Dict[str, float]:
    model.eval()
    hits        = {k: 0 for k in k_list}
    ndcg_scores = {k: 0.0 for k in k_list}
    total       = 0
    invalid_gens = 0

    for enc_input, _dec_input, dec_target, enc_pad_mask in val_loader:
        enc_input    = enc_input.to(device)
        enc_pad_mask = enc_pad_mask.to(device)

        for i in range(enc_input.size(0)):
            candidates, n_invalid = constrained_beam_search(
                model, enc_input[i:i+1], enc_pad_mask[i:i+1],
                tok2item, beam_size, device
            )
            invalid_gens += n_invalid
            target_toks   = tuple(dec_target[i].tolist())
            target_item   = tok2item.get(target_toks)

            if target_item is None:
                total += 1
                continue

            pred_items = [item for item, _ in candidates]
            for k in k_list:
                hits[k]        += recall_at_k(target_item, pred_items, k)
                ndcg_scores[k] += ndcg_at_k(target_item, pred_items, k)
            total += 1

        if total >= max_users:
            break

    metrics = {}
    for k in k_list:
        metrics[f"Recall@{k}"] = hits[k]        / max(total, 1)
        metrics[f"NDCG@{k}"]   = ndcg_scores[k] / max(total, 1)
    metrics["invalid_rate"] = invalid_gens / max(total * beam_size, 1)
    return metrics


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

# Cap training examples per epoch so each epoch takes ~5-10 min on a 1650
MAX_TRAIN_EXAMPLES = 200_000
MAX_VAL_USERS      = 2_000    # users sampled for validation dataset
LOG_EVERY_BATCHES  = 200      # print a progress line every N batches


def train() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    bundle, sem   = load_data()
    train_seqs    = bundle["train_seqs"]
    val_targets   = bundle["val_targets"]
    semantic_ids  = sem["semantic_ids"]
    tok2item      = sem["tok2item"]

    # Build datasets
    full_train_ds = TIGERDataset(train_seqs, val_targets, semantic_ids, mode="train")
    full_val_ds   = TIGERDataset(train_seqs, val_targets, semantic_ids, mode="val")

    # Subsample for tractable training on a 1650
    train_ds = maybe_subsample(full_train_ds, MAX_TRAIN_EXAMPLES)
    val_ds   = maybe_subsample(full_val_ds,   MAX_VAL_USERS)

    print(f"Full train examples : {len(full_train_ds):,}  →  using {len(train_ds):,}")
    print(f"Full val users      : {len(full_val_ds):,}  →  using {len(val_ds):,}")

    train_loader = DataLoader(
        train_ds, batch_size=config.TRANSFORMER_BATCH_SIZE,
        shuffle=True, drop_last=False, num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=8, shuffle=False, drop_last=False, num_workers=0,
    )

    model    = TIGERTransformer().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters    : {n_params:,}")
    print(f"Batches per epoch   : {len(train_loader):,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.TRANSFORMER_LR,
        weight_decay=config.TRANSFORMER_WEIGHT_DECAY,
    )
    total_steps = len(train_loader) * config.TRANSFORMER_EPOCHS
    scheduler   = WarmupCosineScheduler(
        optimizer, config.TRANSFORMER_WARMUP_STEPS, total_steps
    )
    criterion = nn.CrossEntropyLoss(ignore_index=config.PAD_TOKEN)

    start_epoch  = 1
    best_ndcg10  = -1.0
    patience_ctr = 0

    if os.path.exists(config.TRANSFORMER_CKPT):
        print(f"\nFound checkpoint: {config.TRANSFORMER_CKPT}")
        if os.environ.get("TIGER_NO_PROMPT"):
            ans = "y"   # non-interactive: always resume
        else:
            ans = input("Resume training? [Y/n]: ").strip().lower()
        if ans != "n":
            ckpt = torch.load(config.TRANSFORMER_CKPT, map_location=device,
                              weights_only=False)
            model.load_state_dict(ckpt["state_dict"])
            optimizer.load_state_dict(ckpt["optimizer"])
            start_epoch  = ckpt["epoch"] + 1
            best_ndcg10  = ckpt.get("best_ndcg10", -1.0)
            print(f"Resumed from epoch {ckpt['epoch']} (best NDCG@10={best_ndcg10:.4f})")

    print(f"\n{'='*60}")
    print(f"Training TIGER Transformer  (up to {config.TRANSFORMER_EPOCHS} epochs)")
    print(f"  Progress printed every {LOG_EVERY_BATCHES} batches")
    print(f"{'='*60}\n")

    for epoch in range(start_epoch, config.TRANSFORMER_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        n_batches  = 0

        for batch_idx, (enc_input, dec_input, dec_target, enc_pad_mask) in \
                enumerate(train_loader, 1):

            enc_input    = enc_input.to(device)
            dec_input    = dec_input.to(device)
            dec_target   = dec_target.to(device)
            enc_pad_mask = enc_pad_mask.to(device)

            optimizer.zero_grad()
            logits = model(enc_input, dec_input, enc_pad_mask)
            loss   = criterion(
                logits.reshape(-1, logits.size(-1)),
                dec_target.reshape(-1),
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            n_batches  += 1

            # Per-batch progress so you know it's alive
            if batch_idx % LOG_EVERY_BATCHES == 0:
                avg_so_far = epoch_loss / n_batches
                lr_now     = scheduler.get_last_lr()[0]
                print(f"  Epoch {epoch} | batch {batch_idx:>5}/{len(train_loader)} "
                      f"| loss {avg_so_far:.4f} | lr {lr_now:.2e}")

        avg_loss = epoch_loss / max(n_batches, 1)

        # Validate
        print(f"\nEpoch {epoch} — running validation (500 users) ...")
        metrics = validate(model, val_loader, tok2item, device)
        ndcg10  = metrics["NDCG@10"]

        print(
            f"Epoch {epoch:3d}/{config.TRANSFORMER_EPOCHS}  loss={avg_loss:.4f}  "
            + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        )

        if ndcg10 > best_ndcg10:
            best_ndcg10  = ndcg10
            patience_ctr = 0
            torch.save({
                "epoch"      : epoch,
                "state_dict" : model.state_dict(),
                "optimizer"  : optimizer.state_dict(),
                "best_ndcg10": best_ndcg10,
                "metrics"    : metrics,
            }, config.TRANSFORMER_CKPT)
            print(f"  ! New best NDCG@10={best_ndcg10:.4f} — checkpoint saved")
        else:
            patience_ctr += 1
            if patience_ctr >= config.TRANSFORMER_PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break
        print()

    print(f"\n! Training complete. Best val NDCG@10 = {best_ndcg10:.4f}")


if __name__ == "__main__":
    train()
