"""
main.py, Run the complete TIGER pipeline.

Usage:
    python main.py [--from STAGE] [--only STAGE]

Stages: download | preprocess | embeddings | rqvae | transformer | evaluate
"""

import argparse
import os
import sys
import importlib.util

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def _load(module_name: str):
    """Import a sibling module by absolute path — never fails on path issues."""
    path = os.path.join(_HERE, f"{module_name}.py")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Cannot find {path}\n"
            f"Make sure all .py files are in the same folder as main.py:\n  {_HERE}"
        )
    spec   = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module   # register so cross-imports work
    spec.loader.exec_module(module)
    return module


# ── Stages ────────────────────────────────────────────────────────────────────

STAGES = ["download", "preprocess", "embeddings", "rqvae", "transformer", "evaluate"]


def run_download():
    print("\n" + "=" * 60)
    print("STAGE 1 / 6 — Download dataset")
    print("=" * 60)
    _load("download_data").main()


def run_preprocess():
    print("\n" + "=" * 60)
    print("STAGE 2 / 6 — Preprocess")
    print("=" * 60)
    cfg = _load("config")
    if os.path.exists(cfg.SEQUENCES_FILE):
        print("! sequences.pkl already exists — skipping preprocess.")
        return
    _load("preprocess").main()


def run_embeddings():
    print("\n" + "=" * 60)
    print("STAGE 3 / 6 — Content embeddings")
    print("=" * 60)
    cfg = _load("config")
    if os.path.exists(cfg.EMBEDDINGS_FILE):
        size_mb = os.path.getsize(cfg.EMBEDDINGS_FILE) / 1e6
        print(f"! Embeddings already cached ({size_mb:.1f} MB) — skipping.")
        return
    _load("embeddings").main()


def run_rqvae(force_retrain: bool = False):
    print("\n" + "=" * 60)
    print("STAGE 4 / 6 — Train RQ-VAE & extract Semantic IDs")
    print("=" * 60)
    import pickle, torch
    cfg      = _load("config")
    emb_mod  = _load("embeddings")
    rq_mod   = _load("rqvae")
    tr_mod   = _load("train_rqvae")

    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    embeddings = emb_mod.load_embeddings()

    if os.path.exists(cfg.RQVAE_CKPT) and not force_retrain:
        print("Found RQ-VAE checkpoint — loading ...")
        model = rq_mod.RQVAE().to(device)
        ckpt  = torch.load(cfg.RQVAE_CKPT, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(f"  Loaded epoch {ckpt['epoch']}  val_loss={ckpt['val_loss']:.5f}")
    else:
        model = tr_mod.train_rqvae(embeddings, device)

    if os.path.exists(cfg.SEMANTIC_ID_FILE) and not force_retrain:
        print("! Semantic IDs already extracted — skipping.")
        return

    print("\nCodebook usage:")
    rq_mod.codebook_usage(model, embeddings, device)

    print("\nExtracting Semantic IDs ...")
    raw_ids              = rq_mod.extract_semantic_ids(model, embeddings, device)
    semantic_ids, tok2item = rq_mod.assign_suffix_tokens(raw_ids)

    with open(cfg.SEMANTIC_ID_FILE, "wb") as f:
        pickle.dump({"semantic_ids": semantic_ids, "tok2item": tok2item}, f)
    print(f"! Saved {len(semantic_ids):,} Semantic IDs → {cfg.SEMANTIC_ID_FILE}")
    print(f"  Collision rate: {(1 - len(tok2item)/len(semantic_ids))*100:.2f}%")


def run_transformer(force_retrain: bool = False):
    print("\n" + "=" * 60)
    print("STAGE 5 / 6 — Train generative Transformer")
    print("=" * 60)
    cfg = _load("config")
    if os.path.exists(cfg.TRANSFORMER_CKPT) and not force_retrain:
        if os.environ.get("TIGER_NO_PROMPT"):
            print("Non-interactive mode: skipping transformer (checkpoint exists).")
            return
        ans = input("Checkpoint exists. Re-train from scratch? [y/N]: ").strip().lower()
        if ans != "y":
            print("Skipping transformer training.")
            return
    _load("train_transformer").train()


def run_evaluate(split: str = "test"):
    print("\n" + "=" * 60)
    print(f"STAGE 6 / 6 — Evaluate on {split} set")
    print("=" * 60)
    import pickle, torch
    cfg      = _load("config")
    tr_mod   = _load("transformer")
    ev_mod   = _load("evaluate")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(cfg.SEQUENCES_FILE,   "rb") as f: bundle = pickle.load(f)
    with open(cfg.SEMANTIC_ID_FILE, "rb") as f: sem    = pickle.load(f)

    model = tr_mod.TIGERTransformer().to(device)
    ckpt  = torch.load(cfg.TRANSFORMER_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    print(f"Loaded Transformer from epoch {ckpt['epoch']}")

    ev_mod.evaluate(model, bundle, sem["tok2item"], sem["semantic_ids"], device, split=split)


# ── Argument parsing & runner ─────────────────────────────────────────────────

STAGE_FNS = {
    "download"   : run_download,
    "preprocess" : run_preprocess,
    "embeddings" : run_embeddings,
    "rqvae"      : run_rqvae,
    "transformer": run_transformer,
    "evaluate"   : run_evaluate,
}


def parse_args():
    p = argparse.ArgumentParser(description="TIGER full pipeline")
    p.add_argument("--from", dest="from_stage", default="download", choices=STAGES)
    p.add_argument("--only", dest="only_stage", default=None,       choices=STAGES)
    p.add_argument("--retrain-rqvae",        action="store_true")
    p.add_argument("--retrain-transformer",  action="store_true")
    p.add_argument("--eval-split", default="test", choices=["val", "test"])
    return p.parse_args()


def main():
    args = parse_args()

    run_stages = [args.only_stage] if args.only_stage else STAGES[STAGES.index(args.from_stage):]

    print("=" * 60)
    print("TIGER — Generative Retrieval for Recommendation")
    print(f"All modules loaded from: {_HERE}")
    print("=" * 60)
    print(f"Stages to run: {' → '.join(run_stages)}\n")

    for stage in run_stages:
        kwargs = {}
        if stage == "rqvae"       and args.retrain_rqvae:       kwargs["force_retrain"] = True
        if stage == "transformer" and args.retrain_transformer:  kwargs["force_retrain"] = True
        if stage == "evaluate":                                   kwargs["split"] = args.eval_split
        STAGE_FNS[stage](**kwargs)

    print("\n! Pipeline complete.")


if __name__ == "__main__":
    main()
