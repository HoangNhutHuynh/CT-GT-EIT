"""
GNN baseline models for EIT reconstruction.

Three architectures are provided, corresponding to the ablation baselines
reported in the paper:

    GNNBase      —  Basic GraphSAGE (5 layers, no regularisation).
    GNNImproved  —  GraphSAGE with BatchNorm, residual connections, Dropout.
    GNNGAT       —  Multi-head Graph Attention Network (GATConv).

All models share the same interface:
    forward(data) → sigma_hat [N_elem]

and accept a PyG batched Data object with fields:
    data.x          [N_elem, node_in_features]
    data.u          [B, num_measurements]
    data.edge_index [2, E]
    data.batch      [N_elem]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv, GATConv
from torch_geometric.nn import BatchNorm as PyGBatchNorm


# ---------------------------------------------------------------------------
# GraphSAGE — Basic
# ---------------------------------------------------------------------------

class GNNBase(nn.Module):
    """
    Basic five-layer GraphSAGE model for EIT.

    Boundary voltage measurements are embedded by a small MLP and
    broadcast to all nodes before graph message passing.

    Args:
        node_in_features:  Number of input node features (1 for NOSER prior).
        num_measurements:  Length of the voltage measurement vector (208).
        hidden_dim:        Hidden feature dimension.
    """

    def __init__(
        self,
        node_in_features: int = 1,
        num_measurements: int = 208,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()

        self.global_mlp = nn.Sequential(
            nn.Linear(num_measurements, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        in_dim = node_in_features + hidden_dim
        self.convs = nn.ModuleList([
            SAGEConv(in_dim, hidden_dim),
            SAGEConv(hidden_dim, hidden_dim),
            SAGEConv(hidden_dim, hidden_dim),
            SAGEConv(hidden_dim, hidden_dim),
            SAGEConv(hidden_dim, hidden_dim),
        ])

        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, 1),
            nn.Softplus(),
        )

    def forward(self, data: Data) -> torch.Tensor:
        x, edge_index, u, batch = (
            data.x, data.edge_index, data.u, data.batch
        )
        g = self.global_mlp(u)[batch]          # broadcast to nodes
        x = torch.cat([x, g], dim=1)

        for conv in self.convs:
            x = conv(x, edge_index).relu()

        return self.readout(x).squeeze(-1)


# ---------------------------------------------------------------------------
# GraphSAGE — Improved (BatchNorm + residual + Dropout)
# ---------------------------------------------------------------------------

class GNNImproved(nn.Module):
    """
    Improved GraphSAGE with BatchNorm after each layer, residual connections,
    and Dropout regularisation.

    Args:
        node_in_features:  Number of input node features.
        num_measurements:  Voltage measurement vector length.
        hidden_dim:        Hidden feature dimension.
        num_layers:        Number of SAGEConv layers.
        dropout_rate:      Dropout probability.
    """

    def __init__(
        self,
        node_in_features: int = 1,
        num_measurements: int = 208,
        hidden_dim: int = 64,
        num_layers: int = 4,
        dropout_rate: float = 0.2,
    ) -> None:
        super().__init__()

        self.global_mlp = nn.Sequential(
            nn.Linear(num_measurements, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        in_dim = node_in_features + hidden_dim
        self.convs.append(SAGEConv(in_dim, hidden_dim))
        self.norms.append(PyGBatchNorm(hidden_dim))

        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim))
            self.norms.append(PyGBatchNorm(hidden_dim))

        self.dropout = nn.Dropout(p=dropout_rate)

        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, 1),
            nn.Softplus(),
        )

    def forward(self, data: Data) -> torch.Tensor:
        x, edge_index, u, batch = (
            data.x, data.edge_index, data.u, data.batch
        )
        g = self.global_mlp(u)[batch]
        x = torch.cat([x, g], dim=1)

        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            residual = x if i > 0 else None
            x = conv(x, edge_index)
            x = norm(x)
            x = F.relu(x)
            x = self.dropout(x)
            if residual is not None and x.shape == residual.shape:
                x = x + residual

        return self.readout(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Graph Attention Network (GAT)
# ---------------------------------------------------------------------------

class GNNGAT(nn.Module):
    """
    Graph Attention Network for EIT using multi-head GATConv layers.

    Args:
        node_in_features:  Number of input node features.
        num_measurements:  Voltage measurement vector length.
        hidden_dim:        Per-head hidden dimension.
        num_layers:        Number of GATConv layers.
        heads:             Number of attention heads per layer.
    """

    def __init__(
        self,
        node_in_features: int = 1,
        num_measurements: int = 208,
        hidden_dim: int = 32,
        num_layers: int = 3,
        heads: int = 4,
    ) -> None:
        super().__init__()

        self.global_mlp = nn.Sequential(
            nn.Linear(num_measurements, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        in_dim = node_in_features + hidden_dim
        for i in range(num_layers):
            _in = in_dim if i == 0 else hidden_dim * heads
            self.convs.append(GATConv(_in, hidden_dim, heads=heads, concat=True))
            self.norms.append(nn.BatchNorm1d(hidden_dim * heads))

        self.readout = nn.Sequential(
            nn.Linear(hidden_dim * heads, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, 1),
            nn.Softplus(),
        )

    def forward(self, data: Data) -> torch.Tensor:
        x, edge_index, u, batch = (
            data.x, data.edge_index, data.u, data.batch
        )
        g = self.global_mlp(u)[batch]
        x = torch.cat([x, g], dim=1)

        for conv, norm in zip(self.convs, self.norms):
            x = conv(x, edge_index)
            x = norm(x)
            x = F.relu(x)

        return self.readout(x).squeeze(-1)
