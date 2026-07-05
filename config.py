"""
config.py, Central configuration for the TIGER pipeline.
All hyperparameters
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
EMB_DIR    = os.path.join(BASE_DIR, "embeddings")
CKPT_DIR   = os.path.join(BASE_DIR, "checkpoints")

REVIEWS_FILE     = os.path.join(DATA_DIR, "Toys_and_Games.jsonl")
METADATA_FILE    = os.path.join(DATA_DIR, "meta_Toys_and_Games.jsonl")
SEQUENCES_FILE   = os.path.join(DATA_DIR, "sequences.pkl")
ITEM_MAP_FILE    = os.path.join(DATA_DIR, "item_map.pkl")
EMBEDDINGS_FILE  = os.path.join(EMB_DIR,  "item_embeddings.pt")
SEMANTIC_ID_FILE = os.path.join(DATA_DIR, "semantic_ids.pkl")

# ---------------------------------------------------------------------------
# Data preprocessing
# ---------------------------------------------------------------------------
MIN_INTERACTIONS = 5
MAX_SEQ_LEN      = 20

# ---------------------------------------------------------------------------
# Content embeddings
# ---------------------------------------------------------------------------
SENTENCE_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM    = 384
EMBED_BATCH_SIZE = 256

# ---------------------------------------------------------------------------
# RQ-VAE
# ---------------------------------------------------------------------------
RQVAE_LATENT_DIM    = 32
RQVAE_NUM_LEVELS    = 3
RQVAE_CODEBOOK_SIZE = 256
RQVAE_MAX_SUFFIX    = 64    # increased: max collision was 35
RQVAE_HIDDEN_DIMS   = [512, 256, 128]
RQVAE_COMMITMENT_COST = 0.05   # reduced: prevents commitment loss overwhelming recon
RQVAE_LR            = 1e-3
RQVAE_WEIGHT_DECAY  = 1e-5
RQVAE_BATCH_SIZE    = 512
RQVAE_EPOCHS        = 100
RQVAE_PATIENCE      = 10
RQVAE_CKPT          = os.path.join(CKPT_DIR, "rqvae_best.pt")

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------
PAD_TOKEN     = 0
BOS_TOKEN     = 1
EOS_TOKEN     = 2
SPECIAL_TOKENS = 3   # number of special tokens above

def code_to_token(level: int, code_idx: int) -> int:
    """Map (level, codebook index) -> vocabulary token ID."""
    return SPECIAL_TOKENS + level * RQVAE_CODEBOOK_SIZE + code_idx

def suffix_to_token(suffix_val: int) -> int:
    """Map collision-suffix value -> vocabulary token ID."""
    return SPECIAL_TOKENS + RQVAE_NUM_LEVELS * RQVAE_CODEBOOK_SIZE + suffix_val

def vocab_size() -> int:
    return SPECIAL_TOKENS + RQVAE_NUM_LEVELS * RQVAE_CODEBOOK_SIZE + RQVAE_MAX_SUFFIX

def encoder_seq_len() -> int:
    """Tokens in the encoder input: MAX_SEQ_LEN items × (L+1) tokens each."""
    return MAX_SEQ_LEN * (RQVAE_NUM_LEVELS + 1)

def decoder_seq_len() -> int:
    """Tokens the decoder must generate: L codes + 1 suffix."""
    return RQVAE_NUM_LEVELS + 1

# ---------------------------------------------------------------------------
# Generative Retrieval Transformer
# ---------------------------------------------------------------------------
TRANSFORMER_D_MODEL    = 384
TRANSFORMER_N_HEADS    = 6
TRANSFORMER_D_FF       = 1024
TRANSFORMER_ENC_LAYERS = 4
TRANSFORMER_DEC_LAYERS = 4
TRANSFORMER_DROPOUT    = 0.1

TRANSFORMER_BATCH_SIZE   = 64
TRANSFORMER_LR           = 1e-4
TRANSFORMER_WEIGHT_DECAY = 1e-2
TRANSFORMER_EPOCHS       = 50
TRANSFORMER_WARMUP_STEPS = 2000
TRANSFORMER_PATIENCE     = 5
TRANSFORMER_CKPT         = os.path.join(CKPT_DIR, "transformer_best.pt")

# ---------------------------------------------------------------------------
# Inference / evaluation
# ---------------------------------------------------------------------------
BEAM_SIZE = 20
EVAL_K    = [5, 10]
