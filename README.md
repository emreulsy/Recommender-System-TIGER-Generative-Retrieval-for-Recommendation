# TIGER — Generative Retrieval for Recommendation
### Assignment 3 — Recommender Systems, Leiden University

Implementation of TIGER (Transformer Index for GEnerative Recommenders) on the Amazon Toys & Games 2023 dataset.

---

## Requirements

- Python 3.10+
- CUDA-compatible GPU (tested on GTX 1650 4GB and T4 16GB)

Install dependencies:
```bash
pip install torch sentence-transformers tqdm pandas matplotlib
```

---

## Project Structure

```
├── config.py              # All hyperparameters and paths
├── download_data.py       # Downloads Amazon dataset from HuggingFace
├── preprocess.py          # 5-core filtering, sequences, train/val/test split
├── embeddings.py          # Encodes item text with all-MiniLM-L6-v2
├── rqvae.py               # RQ-VAE model (EMA codebook updates)
├── train_rqvae.py         # RQ-VAE training loop + Semantic ID extraction
├── transformer.py         # Encoder-decoder Transformer model + dataset
├── train_transformer.py   # Transformer training loop
├── evaluate.py            # Constrained beam search + NDCG/Recall metrics
├── main.py                # Full pipeline runner
├── test_main.py           # Sanity checks (run before training)
├── TIGER_Colab.ipynb      # Google Colab notebook (T4 GPU)
└── README.md
```

---

## Running Locally

### Step 1 — Sanity check
Run this before anything else to verify all modules are working:
```bash
python test_main.py
```
Expected output: 19/19 tests passing.

### Step 2 — Run the full pipeline
```bash
python main.py
```

This runs all 6 stages in order:
1. **Download** — fetches dataset from HuggingFace (~2 GB)
2. **Preprocess** — 5-core filtering, sequence building, leave-one-out split
3. **Embeddings** — encodes item text with all-MiniLM-L6-v2 (384-dim)
4. **RQ-VAE** — trains residual quantizer, extracts Semantic IDs
5. **Transformer** — trains encoder-decoder Transformer
6. **Evaluate** — beam search evaluation on test set

Each stage skips automatically if its output already exists, so you can safely re-run after a crash.

### Useful flags
```bash
# Start from a specific stage (skips earlier ones)
python main.py --from rqvae

# Run only one stage
python main.py --only evaluate

# Force retrain RQ-VAE or Transformer
python main.py --from rqvae --retrain-rqvae
python main.py --from transformer --retrain-transformer

# Evaluate on validation set instead of test
python main.py --only evaluate --eval-split val
```

---

## Running on Google Colab (T4 GPU)

### One-time setup
1. Open `TIGER_Colab.ipynb` at [colab.research.google.com](https://colab.research.google.com)
2. Go to `Runtime → Change runtime type → T4 GPU → Save`
3. Create this folder structure in your Google Drive:
```
MyDrive/tiger_assignment/
├── code/          ← upload all .py files here
├── data/          ← pipeline outputs saved here automatically
├── embeddings/    ← cached embeddings saved here
└── checkpoints/   ← model checkpoints saved here
```

### Running the notebook
Run cells in order 1 → 10:

| Cell | Action |
|------|--------|
| 1 | Mount Google Drive |
| 2 | Install dependencies, verify T4 GPU |
| 3 | Upload all `.py` files to Drive |
| 4 | Configure paths to point to Drive |
| 5 | Download dataset (skips if already in Drive) |
| 6 | Preprocess (skips if already done) |
| 7 | Generate embeddings (skips if already done) |
| 8 | Train RQ-VAE (loads checkpoint if available) |
| 9 | Train Transformer (loads checkpoint if available) |
| 10 | Evaluate on test set |

All outputs (data, embeddings, checkpoints) are saved to Google Drive so nothing is lost if the session disconnects.

---

## Dataset

**Amazon Reviews 2023 — Toys and Games**  
Source: [HuggingFace McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)

Downloaded automatically by `download_data.py` / Cell 5. Two files are required:
- `Toys_and_Games.jsonl` — user reviews and interactions
- `meta_Toys_and_Games.jsonl` — item metadata (title, brand, categories, description)

To download manually if automatic download fails:
1. Go to the HuggingFace link above
2. Navigate to `raw/review_categories/` and download `Toys_and_Games.jsonl`
3. Navigate to `raw/meta_categories/` and download `meta_Toys_and_Games.jsonl`
4. Place both files in the `data/` folder

---

## Reproducing Results

### Stage 1–3: Data and embeddings
```bash
python download_data.py
python preprocess.py
python embeddings.py
```

### Stage 4: RQ-VAE
```bash
python train_rqvae.py
```
Expected: all 3 codebook levels reach 100% utilisation.

### Stage 5: Transformer
```bash
python train_transformer.py
```
Expected: ~50 epochs, best val NDCG@10 ≈ 0.046.

### Stage 6: Evaluation
```bash
python evaluate.py
```
Expected results (5,000 test users, beam size 20):

| Metric | Value |
|--------|-------|
| Recall@5 | 0.0144 |
| NDCG@5 | 0.0103 |
| Recall@10 | 0.0202 |
| NDCG@10 | 0.0122 |
| Invalid generation rate | 4.68% |

---

## Key Hyperparameters

| Parameter | Value |
|-----------|-------|
| Sentence encoder | all-MiniLM-L6-v2 (384-dim) |
| RQ-VAE levels (L) | 3 |
| Codebook size (K) | 256 per level |
| Transformer d_model | 384 |
| Attention heads | 6 |
| Encoder/Decoder layers | 4 each |
| Beam size | 20 |
| Max sequence length | 20 items |

All hyperparameters can be modified in `config.py`.

---

## Authors
- Theodoros-Marios Adalakis (s4996321)
- Emre Ulusoy (s4928539)
- A.S.M. Fazle Rabbi (s4966317)

Leiden University — Recommender Systems 2025/2026
