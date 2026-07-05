"""
transformer.py, TIGER Encoder-Decoder Transformer for generative recommendation.

Architecture (TIGER paper, Section 3.2):
  - Encoder : bidirectional Transformer over flattened Semantic ID history
  - Decoder : autoregressive Transformer generating the next item's Semantic ID
  - Shared token vocabulary across all codebook levels + suffix

Dataset class:
  - Builds (encoder_input, decoder_input, decoder_target) triples
  - Data augmentation: all subsequences of each user's training history
"""

import math
import pickle
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset

import config


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TIGERDataset(Dataset):
    """
    Each example is one (history → next_item) prediction task.

    For training   : uses all subsequences of train_seq (augmentation)
    For validation : one example per user  (train_seq → val_target)
    For testing    : one example per user  (train_seq + val_target → test_target)

    Returns:
        enc_input  : LongTensor [encoder_seq_len]   padded history tokens
        dec_input  : LongTensor [decoder_seq_len]   [BOS, c0, c1, ..., c_{L-1}]
        dec_target : LongTensor [decoder_seq_len]   [c0, c1, ..., c_{L-1}, suffix]
        enc_pad_mask: BoolTensor [encoder_seq_len]  True = PAD (ignore)
    """

    def __init__(
        self,
        sequences  : Dict[str, List[int]],
        targets    : Dict[str, int],
        semantic_ids: Dict[int, Tuple[int, ...]],
        mode       : str = "train",   # "train" | "val" | "test"
        val_targets: Optional[Dict[str, int]] = None,   # needed for test mode
    ):
        assert mode in ("train", "val", "test")
        self.semantic_ids = semantic_ids
        self.tok_per_item = config.RQVAE_NUM_LEVELS + 1   # L codes + 1 suffix
        self.enc_len      = config.encoder_seq_len()      # MAX_SEQ_LEN * tok_per_item
        self.dec_len      = config.decoder_seq_len()      # L + 1 tokens

        # Build flat list of (history_as_items, target_item_id)
        self.examples: List[Tuple[List[int], int]] = []

        for user, target_id in targets.items():
            if user not in sequences:
                continue
            if target_id not in semantic_ids:
                continue

            history = sequences[user]   # list of int item ids

            if mode == "train":
                # All subsequences of length >= 1
                for end in range(1, len(history) + 1):
                    sub_history = history[max(0, end - config.MAX_SEQ_LEN): end]
                    # Target is the next item — but in train mode the *target*
                    # dict already contains the next item beyond train_seq, so
                    # we also create examples where intermediate items are targets.
                    # Here history[end-1] is the last training item; we predict it
                    # from the prefix.
                    if end < len(history):
                        self.examples.append((history[:end], history[end]))
                # Finally: predict the actual target from the full history
                self.examples.append((history, target_id))

            elif mode == "val":
                # Full training history → val target
                trimmed = history[-config.MAX_SEQ_LEN:]
                self.examples.append((trimmed, target_id))

            else:  # test
                # History = train_seq + val_item
                val_id = val_targets[user] if val_targets and user in val_targets else None
                if val_id is not None:
                    extended = (history + [val_id])[-config.MAX_SEQ_LEN:]
                else:
                    extended = history[-config.MAX_SEQ_LEN:]
                self.examples.append((extended, target_id))

    def __len__(self) -> int:
        return len(self.examples)

    def _history_to_tokens(self, history: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Flatten item history into a padded token sequence + padding mask."""
        tokens = []
        for item_id in history:
            tokens.extend(self.semantic_ids[item_id])   # L+1 tokens per item

        # Truncate to enc_len from the left (keep most recent)
        if len(tokens) > self.enc_len:
            tokens = tokens[-self.enc_len:]

        # Left-pad with PAD
        pad_len = self.enc_len - len(tokens)
        padded  = [config.PAD_TOKEN] * pad_len + tokens
        mask    = [True] * pad_len + [False] * len(tokens)   # True = ignore

        return (torch.tensor(padded, dtype=torch.long),
                torch.tensor(mask,   dtype=torch.bool))

    def __getitem__(self, idx: int):
        history, target_id = self.examples[idx]

        # Filter history to items that have semantic IDs
        history = [i for i in history if i in self.semantic_ids]

        enc_input, enc_pad_mask = self._history_to_tokens(history)

        # Target semantic ID: (c0, c1, ..., c_{L-1}, suffix)
        target_tokens = self.semantic_ids[target_id]   # tuple of L+1 ints

        # Decoder input  : [BOS, c0, c1, ..., c_{L-1}]   (shift right by 1)
        dec_input  = torch.tensor(
            [config.BOS_TOKEN] + list(target_tokens[:-1]), dtype=torch.long
        )
        # Decoder target : [c0, c1, ..., c_{L-1}, suffix]
        dec_target = torch.tensor(list(target_tokens), dtype=torch.long)

        return enc_input, dec_input, dec_target, enc_pad_mask


# ---------------------------------------------------------------------------
# Positional Encoding
# ---------------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (fixed, not learned)."""

    def __init__(self, d_model: int, max_len: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, seq_len, d_model]
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ---------------------------------------------------------------------------
# TIGER Transformer
# ---------------------------------------------------------------------------

import warnings

class TIGERTransformer(nn.Module):
    """
    Encoder-Decoder Transformer for Semantic ID generation.

    Encoder: bidirectional (no causal mask) over history token sequence.
    Decoder: autoregressive with causal mask, generates target tokens.
    """

    def __init__(
        self,
        vocab_size  : int   = None,
        d_model     : int   = config.TRANSFORMER_D_MODEL,
        n_heads     : int   = config.TRANSFORMER_N_HEADS,
        d_ff        : int   = config.TRANSFORMER_D_FF,
        enc_layers  : int   = config.TRANSFORMER_ENC_LAYERS,
        dec_layers  : int   = config.TRANSFORMER_DEC_LAYERS,
        dropout     : float = config.TRANSFORMER_DROPOUT,
        enc_seq_len : int   = None,
        dec_seq_len : int   = None,
    ):
        super().__init__()
        if vocab_size  is None: vocab_size  = config.vocab_size()
        if enc_seq_len is None: enc_seq_len = config.encoder_seq_len()
        if dec_seq_len is None: dec_seq_len = config.decoder_seq_len()

        self.d_model    = d_model
        self.dec_seq_len = dec_seq_len

        # Shared token embedding (encoder + decoder share weights)
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=config.PAD_TOKEN)
        nn.init.normal_(self.tok_emb.weight, mean=0, std=d_model ** -0.5)
        # Zero out PAD embedding
        with torch.no_grad():
            self.tok_emb.weight[config.PAD_TOKEN].fill_(0)

        self.enc_pos = PositionalEncoding(d_model, enc_seq_len, dropout)
        self.dec_pos = PositionalEncoding(d_model, dec_seq_len + 1, dropout)

        # Core Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.encoder    = nn.TransformerEncoder(encoder_layer, num_layers=enc_layers,
                                                norm=nn.LayerNorm(d_model))
        self.decoder    = nn.TransformerDecoder(decoder_layer, num_layers=dec_layers,
                                                norm=nn.LayerNorm(d_model))
        self.output_proj = nn.Linear(d_model, vocab_size, bias=False)

        # Tie output projection weights to token embedding (weight tying)
        self.output_proj.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @staticmethod
    def _causal_mask(sz: int, device: torch.device) -> torch.Tensor:
        """Upper-triangular additive mask: -inf for future positions."""
        return torch.triu(
            torch.full((sz, sz), float("-inf"), device=device), diagonal=1
        )

    def encode(
        self,
        src     : torch.Tensor,   # [B, enc_seq_len]
        src_mask: torch.Tensor,   # [B, enc_seq_len]  BoolTensor, True = PAD
    ) -> torch.Tensor:
        """Run encoder; returns memory [B, enc_seq_len, d_model]."""
        x = self.enc_pos(self.tok_emb(src) * math.sqrt(self.d_model))
        return self.encoder(x, src_key_padding_mask=src_mask)

    def decode(
        self,
        tgt    : torch.Tensor,   # [B, dec_step]
        memory : torch.Tensor,   # [B, enc_seq_len, d_model]
        mem_mask: torch.Tensor,  # [B, enc_seq_len]  BoolTensor
    ) -> torch.Tensor:
        """Run decoder step(s); returns logits [B, dec_step, vocab_size]."""
        tgt_len = tgt.size(1)
        causal  = self._causal_mask(tgt_len, tgt.device)
        x       = self.dec_pos(self.tok_emb(tgt) * math.sqrt(self.d_model))
        out     = self.decoder(
            x, memory,
            tgt_mask=causal,
            memory_key_padding_mask=mem_mask,
        )
        return self.output_proj(out)   # [B, dec_step, vocab_size]

    def forward(
        self,
        enc_input   : torch.Tensor,   # [B, enc_seq_len]
        dec_input   : torch.Tensor,   # [B, dec_seq_len]
        enc_pad_mask: torch.Tensor,   # [B, enc_seq_len]
    ) -> torch.Tensor:
        """Full forward pass; returns logits [B, dec_seq_len, vocab_size]."""
        memory = self.encode(enc_input, enc_pad_mask)
        return self.decode(dec_input, memory, enc_pad_mask)
