"""
train_rqvae.py, Train the RQ-VAE and extract Semantic IDs.

Steps:
  1. Load cached item embeddings.
  2. Train RQ-VAE with reconstruction + commitment + codebook loss.
  3. After training, extract raw code tuples for every item.
  4. Assign suffix tokens to handle collisions.
  5. Save semantic_ids.pkl and tok2item.pkl.

"""

import os
import pickle

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

import config
from embeddings import load_embeddings
from rqvae import RQVAE, extract_semantic_ids, assign_suffix_tokens, codebook_usage


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_rqvae(embeddings: torch.Tensor, device: torch.device) -> RQVAE:
    """Train the RQ-VAE and return the best model."""
    os.makedirs(config.CKPT_DIR, exist_ok=True)

    # Split: 95% train, 5% val (val is just for monitoring; items are not users)
    n_val   = max(1, int(0.05 * len(embeddings)))
    n_train = len(embeddings) - n_val
    train_ds, val_ds = random_split(
        TensorDataset(embeddings),
        [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(train_ds, batch_size=config.RQVAE_BATCH_SIZE,
                              shuffle=True,  drop_last=False)
    val_loader   = DataLoader(val_ds,   batch_size=config.RQVAE_BATCH_SIZE,
                              shuffle=False, drop_last=False)

    model     = RQVAE().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.RQVAE_LR,
        weight_decay=config.RQVAE_WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    best_val_loss = float("inf")
    WARMUP_EPOCHS = 5   # do not save checkpoint before this epoch
    patience_ctr  = 0

    print(f"\n{'='*55}")
    print(f"Training RQ-VAE for up to {config.RQVAE_EPOCHS} epochs ...")
    print(f"  Device   : {device}")
    print(f"  Levels   : {config.RQVAE_NUM_LEVELS}   Codebook K: {config.RQVAE_CODEBOOK_SIZE}")
    print(f"  Latent   : {config.RQVAE_LATENT_DIM}   Batch: {config.RQVAE_BATCH_SIZE}")
    print(f"{'='*55}\n")

    for epoch in range(1, config.RQVAE_EPOCHS + 1):
        # ---- train ----
        model.train()
        train_loss = train_recon = 0.0
        for (batch,) in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss, recon, _ = model(batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss  += loss.item()  * len(batch)
            train_recon += recon.item() * len(batch)

        train_loss  /= n_train
        train_recon /= n_train

        # ---- validate ----
        model.eval()
        val_loss = val_recon = 0.0
        with torch.no_grad():
            for (batch,) in val_loader:
                batch = batch.to(device)
                loss, recon, _ = model(batch)
                val_loss  += loss.item()  * len(batch)
                val_recon += recon.item() * len(batch)
        val_loss  /= n_val
        val_recon /= n_val

        scheduler.step(val_loss)

        print(f"Epoch {epoch:3d}/{config.RQVAE_EPOCHS}  "
              f"train_loss={train_loss:.5f}  recon={train_recon:.5f}  "
              f"val_loss={val_loss:.5f}  val_recon={val_recon:.5f}")

        # ---- checkpoint ----
        if val_loss < best_val_loss and epoch >= WARMUP_EPOCHS:
            best_val_loss = val_loss
            patience_ctr  = 0
            torch.save({
                "epoch"     : epoch,
                "state_dict": model.state_dict(),
                "optimizer" : optimizer.state_dict(),
                "val_loss"  : val_loss,
            }, config.RQVAE_CKPT)
        else:
            patience_ctr += 1
            if patience_ctr >= config.RQVAE_PATIENCE:
                print(f"Early stopping at epoch {epoch} "
                      f"(no improvement for {config.RQVAE_PATIENCE} epochs)")
                break

    # Load best weights
    ckpt = torch.load(config.RQVAE_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    print(f"\n! Best model from epoch {ckpt['epoch']} "
          f"(val_loss={ckpt['val_loss']:.5f})")
    return model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load embeddings
    embeddings = load_embeddings()   # FloatTensor [N, D]

    # 2. Train (or resume)
    if os.path.exists(config.RQVAE_CKPT):
        print(f"\nFound existing checkpoint at {config.RQVAE_CKPT}")
        if os.environ.get("TIGER_NO_PROMPT"):
            answer = "n"   # non-interactive: load existing checkpoint
        else:
            answer = input("Re-train from scratch? [y/N]: ").strip().lower()
        if answer == "y":
            model = train_rqvae(embeddings, device)
        else:
            model = RQVAE().to(device)
            ckpt  = torch.load(config.RQVAE_CKPT, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["state_dict"])
            print(f"Loaded checkpoint from epoch {ckpt['epoch']}")
    else:
        model = train_rqvae(embeddings, device)

    # 3. Codebook usage analysis
    print("\nCodebook usage analysis:")
    codebook_usage(model, embeddings, device)

    # 4. Extract semantic IDs
    print("\nExtracting semantic IDs ...")
    raw_ids = extract_semantic_ids(model, embeddings, device)

    # 5. Assign suffix tokens (handle collisions)
    print("Assigning suffix tokens ...")
    semantic_ids, tok2item = assign_suffix_tokens(raw_ids)

    # 6. Save
    payload = {
        "semantic_ids": semantic_ids,   # {int_id -> token_tuple}
        "tok2item"    : tok2item,       # {token_tuple -> int_id}
    }
    with open(config.SEMANTIC_ID_FILE, "wb") as f:
        pickle.dump(payload, f)
    print(f"\n! Saved semantic IDs → {config.SEMANTIC_ID_FILE}")
    print(f"  {len(semantic_ids):,} items assigned Semantic IDs")
    print(f"  {len(tok2item):,} unique token tuples (vocab entries)")

    collision_rate = 1 - len(tok2item) / len(semantic_ids)
    print(f"  Collision rate: {collision_rate*100:.2f}%")


if __name__ == "__main__":
    main()
