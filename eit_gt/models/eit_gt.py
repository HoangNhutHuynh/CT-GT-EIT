"""
EIT-GT: CT-Informed Graph Transformer for Lung EIT Reconstruction.

Architecture overview (paper Section 2.3):
    1. Laplacian positional encoding (PE) — computed once per mesh.
    2. Multi-stream feature encoder — projects each input modality
       (NOSER prior, boundary voltages, PE) into a shared latent space
       and fuses them into a single node feature tensor H^(0).
    3. Graph-Transformer core — L stacked encoder blocks, each consisting
       of multi-head self-attention (MHSA) + FFN + residual + LayerNorm.
    4. Readout MLP + Softplus — maps per-node embeddings to scalar
       conductivity estimates with guaranteed non-negativity.

Input tensors (per batch):
    data.x          [N_elem, 1]       NOSER conductivity prior
    data.u          [B, 208]          Boundary voltage measurements
    data.edge_index [2, N_edges]      FEM mesh graph (used only for PE)
    data.pe         [N_elem, k]       Laplacian PE (attached by AddLaplacianPE)

Output:
    sigma_hat       [N_elem]          Predicted conductivity (Softplus-activated)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data


# ---------------------------------------------------------------------------
# Laplacian Positional Encoding
# ---------------------------------------------------------------------------

def compute_laplacian_pe(edge_index: torch.Tensor, num_nodes: int, k: int) -> torch.Tensor:
    """
    Compute the first k non-trivial Laplacian eigenvectors for a graph.

    Uses the unnormalised graph Laplacian L = D - A, where D is the degree
    matrix and A is the binary adjacency matrix. The k eigenvectors
    corresponding to the k smallest non-zero eigenvalues are returned as
    positional encodings.

    Args:
        edge_index: Graph connectivity, shape [2, E].
        num_nodes:  Total number of nodes N.
        k:          Number of eigenvectors to retain.

    Returns:
        PE matrix, shape [N, k].
    """
    device = edge_index.device
    row, col = edge_index[0], edge_index[1]

    # Degree vector
    deg = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    deg.scatter_add_(0, row, torch.ones(row.shape[0], dtype=torch.float32, device=device))

    # Dense Laplacian (feasible for typical EIT mesh sizes ~1000–3000 nodes)
    L = torch.diag(deg)
    L[row, col] -= 1.0

    # Eigendecomposition (returns eigenvalues in ascending order)
    eigenvalues, eigenvectors = torch.linalg.eigh(L.cpu())

    # Skip the trivial zero eigenvalue (first one); take next k
    pe = eigenvectors[:, 1: k + 1]  # [N, k]
    return pe.to(device)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class FeedForward(nn.Module):
    """Position-wise FFN: Linear → GELU → Dropout → Linear."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerEncoderBlock(nn.Module):
    """
    Single Transformer encoder block (Eq. 3 in the paper):
        H'       = LayerNorm(H^(l) + MHSA(H^(l)))
        H^(l+1)  = LayerNorm(H'   + FFN(H'))
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ff = FeedForward(d_model, d_ff=d_model * 4, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N_elem, d_model]
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + self.drop(attn_out))
        x = self.norm2(x + self.ff(x))
        return x


# ---------------------------------------------------------------------------
# EIT-GT model
# ---------------------------------------------------------------------------

class EITGT(nn.Module):
    """
    EIT Graph Transformer (EIT-GT).

    Args:
        num_measurements: Number of independent boundary voltage values (208
                          for 16-electrode adjacent-injection protocol).
        hidden_dim:       Shared latent dimension d_h (default 128).
        num_layers:       Number of stacked Transformer encoder blocks L
                          (default 13).
        num_heads:        Multi-head self-attention heads N_h (default 8).
        k_pe:             Laplacian PE dimension k (default 16).
        dropout:          Dropout rate for attention and FFN layers.
    """

    def __init__(
        self,
        num_measurements: int = 208,
        hidden_dim: int = 128,
        num_layers: int = 13,
        num_heads: int = 8,
        k_pe: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.k_pe = k_pe

        # --- Stream 1: NOSER conductivity prior ---
        # Input: [N_elem, 1]  →  [N_elem, d_h]
        self.noser_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # --- Stream 2: Boundary voltage measurements ---
        # Input: [B, num_measurements]  →  [B, d_h]  (broadcast to all nodes)
        self.voltage_encoder = nn.Sequential(
            nn.Linear(num_measurements, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # --- Stream 3: Laplacian positional encoding ---
        # Input: [N_elem, k]  →  [N_elem, d_h]
        self.pe_encoder = nn.Sequential(
            nn.Linear(k_pe, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Fuse the three streams: 3 × d_h → d_h
        self.fusion = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.GELU(),
        )

        # --- Graph-Transformer core (L encoder blocks) ---
        self.transformer = nn.ModuleList(
            [TransformerEncoderBlock(hidden_dim, num_heads, dropout)
             for _ in range(num_layers)]
        )

        # --- Readout: d_h → 1 with non-negativity ---
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, 1),
            nn.Softplus(),   # guarantees σ̂ > 0
        )

    # ------------------------------------------------------------------

    def forward(self, data: Data) -> torch.Tensor:
        """
        Forward pass.

        Args:
            data: PyG Data batch with fields x, u, edge_index, pe, batch.

        Returns:
            sigma_hat: Predicted conductivity, shape [total_N_elem].
        """
        x = data.x          # [total_N_elem, 1]
        u = data.u          # [B, 208]
        pe = data.pe        # [total_N_elem, k]
        batch = data.batch  # [total_N_elem]  — maps nodes to batch items

        B = u.shape[0]
        N = x.shape[0]

        # Encode each stream
        h_noser = self.noser_encoder(x)                          # [N, d_h]
        h_voltage = self.voltage_encoder(u)[batch]               # [N, d_h]
        h_pe = self.pe_encoder(pe)                               # [N, d_h]

        # Fuse and reshape for transformer: [B, max_N, d_h]
        h = self.fusion(torch.cat([h_noser, h_voltage, h_pe], dim=-1))  # [N, d_h]

        # Pad to uniform length within batch for batch_first MHSA
        h_padded, mask = self._to_dense(h, batch, B)  # [B, max_N, d_h]

        # Transformer encoder blocks
        for block in self.transformer:
            h_padded = block(h_padded)

        # Unpad back to ragged format
        h = self._from_dense(h_padded, batch, N)  # [N, d_h]

        # Readout
        sigma_hat = self.readout(h).squeeze(-1)    # [N]
        return sigma_hat

    # ------------------------------------------------------------------
    # Batching helpers (ragged → dense → ragged)
    # ------------------------------------------------------------------

    @staticmethod
    def _to_dense(
        h: torch.Tensor, batch: torch.Tensor, B: int
    ):
        """Pad node features to a dense [B, max_N, d_h] tensor."""
        counts = torch.bincount(batch, minlength=B)
        max_n = int(counts.max().item())
        d = h.shape[-1]
        device = h.device

        h_dense = torch.zeros(B, max_n, d, device=device)
        mask = torch.ones(B, max_n, dtype=torch.bool, device=device)

        ptr = 0
        for b in range(B):
            n = int(counts[b].item())
            h_dense[b, :n] = h[ptr: ptr + n]
            mask[b, :n] = False
            ptr += n

        return h_dense, mask

    @staticmethod
    def _from_dense(
        h_dense: torch.Tensor, batch: torch.Tensor, total_n: int
    ) -> torch.Tensor:
        """Extract padded node features back to ragged format [total_N, d_h]."""
        B = h_dense.shape[0]
        d = h_dense.shape[-1]
        device = h_dense.device
        counts = torch.bincount(batch, minlength=B)

        out = torch.zeros(total_n, d, device=device)
        ptr = 0
        for b in range(B):
            n = int(counts[b].item())
            out[ptr: ptr + n] = h_dense[b, :n]
            ptr += n
        return out
