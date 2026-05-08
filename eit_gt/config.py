"""
Centralised configuration for EIT-GT training and evaluation.

All hyperparameters are defined here. Override via command-line arguments
in train.py / evaluate.py, or modify this file directly for quick experiments.
"""

import random
import numpy as np
import torch


class Config:
    # -------------------------------------------------------------------------
    # Paths
    # -------------------------------------------------------------------------
    DATA_DIR: str = "data"
    CHECKPOINT_DIR: str = "checkpoints"
    RESULTS_DIR: str = "results"

    # -------------------------------------------------------------------------
    # Model
    # -------------------------------------------------------------------------
    MODEL_TYPE: str = "eit_gt"      # "eit_gt" | "sage" | "improved" | "gat"
    HIDDEN_DIM: int = 128           # Hidden feature dimension d_h
    NUM_LAYERS: int = 13            # Transformer / GNN depth L
    NUM_HEADS: int = 8              # Multi-head self-attention heads N_h
    K_PE: int = 16                  # Laplacian positional encoding dimension k
    DROPOUT_RATE: float = 0.1       # Dropout (baselines only)
    GAT_HEADS: int = 4              # Attention heads for GAT baseline

    # -------------------------------------------------------------------------
    # Training
    # -------------------------------------------------------------------------
    NUM_EPOCHS: int = 200
    BATCH_SIZE: int = 32
    LEARNING_RATE: float = 1e-3
    WEIGHT_DECAY: float = 1e-4
    GRADIENT_CLIP_NORM: float = 1.0
    VALIDATION_SPLIT: float = 0.1   # Fraction of data used for validation
    TEST_SPLIT: float = 0.1         # Fraction of data used for testing

    # -------------------------------------------------------------------------
    # Loss function
    # -------------------------------------------------------------------------
    LOSS_ALPHA: float = 0.90        # MSE weight: alpha*MSE + (1-alpha)*(1-SSIM)
    LOSS_DATA_RANGE: float = 1.0    # Conductivity range for SSIM normalisation

    # -------------------------------------------------------------------------
    # Scheduler
    # -------------------------------------------------------------------------
    LR_PATIENCE: int = 10           # Epochs before ReduceLROnPlateau fires
    LR_FACTOR: float = 0.5          # Multiplicative LR reduction factor

    # -------------------------------------------------------------------------
    # Reproducibility & hardware
    # -------------------------------------------------------------------------
    SEED: int = 42
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

    @classmethod
    def setup_seed(cls) -> None:
        """Fix all random seeds for reproducibility."""
        torch.manual_seed(cls.SEED)
        np.random.seed(cls.SEED)
        random.seed(cls.SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cls.SEED)

    @classmethod
    def from_args(cls, args) -> "Config":
        """
        Populate Config from an argparse.Namespace returned by train.py.
        Only attributes present in args override the class defaults.
        """
        mapping = {
            "model":       "MODEL_TYPE",
            "data_dir":    "DATA_DIR",
            "epochs":      "NUM_EPOCHS",
            "batch_size":  "BATCH_SIZE",
            "lr":          "LEARNING_RATE",
            "hidden_dim":  "HIDDEN_DIM",
            "num_layers":  "NUM_LAYERS",
            "num_heads":   "NUM_HEADS",
            "alpha":       "LOSS_ALPHA",
            "k_pe":        "K_PE",
            "seed":        "SEED",
            "device":      "DEVICE",
        }
        for arg_name, cfg_name in mapping.items():
            if hasattr(args, arg_name) and getattr(args, arg_name) is not None:
                setattr(cls, cfg_name, getattr(args, arg_name))
        return cls
