"""Dataset, models, loss and metrics shared by train.py and test_eitgt.py."""
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GraphUNet, SAGEConv
from torch_geometric.utils import scatter, to_dense_batch

R = 128  # raster side, must match prepare_data.R


# --------------------------------------------------------------------------- data
class CachedEIT(torch.utils.data.Dataset):
    """Loads cached slices, keeps the first k PE columns and normalises x, u with TRAIN stats."""

    def __init__(self, cache_dir, names, k):
        self.paths = [os.path.join(cache_dir, n + ".pt") for n in names]
        self.names = list(names)
        self.k = k
        nm = json.load(open(os.path.join(cache_dir, "norm.json")))
        self.xm, self.xs = nm["x_mean"], nm["x_std"]
        self.um, self.us = torch.tensor(nm["u_mean"]), torch.tensor(nm["u_std"])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        d = torch.load(self.paths[i], weights_only=False)
        d.x_raw = d.x.view(-1)
        d.x = (d.x - self.xm) / self.xs
        d.u = (d.u - self.um) / self.us
        d.pe = d.pe[:, : self.k].float() * math.sqrt(d.num_nodes)  # unit-norm eigvecs -> O(1) entries
        d.rast = d.rast.long()
        d.idx = torch.tensor([i])
        return d


# --------------------------------------------------------------------------- EIT-GT
class Block(nn.Module):
    """Post-norm encoder block (paper Eq. 3) with a key-padding mask for ragged batches."""

    def __init__(self, d, heads, p):
        super().__init__()
        self.h, self.p = heads, p
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(p), nn.Linear(4 * d, d))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, x, mask):  # x [B,N,d], mask [B,N] True = real element
        B, N, d = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        # no padding (batch of 1) -> mask=None lets PyTorch use flash attention (memory linear in N)
        m = None if mask.all() else mask[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=m,
                                           dropout_p=self.p if self.training else 0.0)
        x = self.n1(x + F.dropout(self.o(a.transpose(1, 2).reshape(B, N, d)), self.p, self.training))
        return self.n2(x + F.dropout(self.ff(x), self.p, self.training))


def flip_signs(data):
    """Eigenvector sign is arbitrary: random flip per graph and per column."""
    s = torch.randint(0, 2, (data.num_graphs, data.pe.shape[1]), device=data.pe.device) * 2 - 1
    return data.pe * s[data.batch]


def _mlp(i, d):
    return nn.Sequential(nn.Linear(i, d), nn.GELU(), nn.Linear(d, d))


class EITGT(nn.Module):
    """Voltage stream (always) + NOSER stream + Laplacian-PE stream -> fusion -> L blocks -> Softplus."""

    def __init__(self, n_meas, hidden=128, layers=13, heads=8, k=16, use_noser=True, use_pe=True, dropout=0.1):
        super().__init__()
        assert hidden % heads == 0, "hidden must be divisible by heads"
        self.enc_u = _mlp(n_meas, hidden)
        self.enc_x = _mlp(1, hidden) if use_noser else None
        self.enc_pe = _mlp(k, hidden) if use_pe and k > 0 else None
        n = 1 + (self.enc_x is not None) + (self.enc_pe is not None)
        self.fuse = nn.Sequential(nn.Linear(n * hidden, hidden), nn.GELU())
        self.blocks = nn.ModuleList(Block(hidden, heads, dropout) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.GELU(), nn.Linear(2 * hidden, 1), nn.Softplus())

    def forward(self, data):
        b = data.batch
        h = [self.enc_u(data.u)[b]]
        if self.enc_x is not None:
            h.append(self.enc_x(data.x))
        if self.enc_pe is not None:
            h.append(self.enc_pe(flip_signs(data) if self.training else data.pe))
        h, mask = to_dense_batch(self.fuse(torch.cat(h, -1)), b)
        for blk in self.blocks:
            h = blk(h, mask)
        return self.head(h[mask]).squeeze(-1)


# --------------------------------------------------------------------------- baselines
class GraphResNet(nn.Module):
    """GraphSAGE + LayerNorm + residual + dropout.

    LayerNorm, not BatchNorm: with one slice per step BatchNorm's running statistics
    came from single graphs and made eval-mode outputs explode (val loss ~1e7)."""

    def __init__(self, n_meas, hidden=128, layers=13, dropout=0.2, k=0):
        super().__init__()
        self.k = k  # > 0: also receives the Laplacian encoding, as EIT-GT does
        self.g = nn.Sequential(nn.Linear(n_meas, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.convs = nn.ModuleList([SAGEConv(1 + hidden + k, hidden)] + [SAGEConv(hidden, hidden) for _ in range(layers - 1)])
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.ReLU(), nn.Linear(2 * hidden, 1), nn.Softplus())

    def forward(self, data):
        h = [data.x, self.g(data.u)[data.batch]]
        if self.k:
            h.append(flip_signs(data) if self.training else data.pe)
        x = torch.cat(h, 1)
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            h = self.drop(F.relu(norm(conv(x, data.edge_index))))
            x = h + x if i > 0 else h
        return self.head(x).squeeze(-1)


class GraphUNetEIT(nn.Module):
    def __init__(self, n_meas, hidden=128, depth=3):
        super().__init__()
        self.g = nn.Sequential(nn.Linear(n_meas, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.unet = GraphUNet(1 + hidden, hidden, hidden, depth)
        self.head = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.ReLU(), nn.Linear(2 * hidden, 1), nn.Softplus())

    def forward(self, data):
        x = torch.cat([data.x, self.g(data.u)[data.batch]], 1)
        return self.head(F.relu(self.unet(x, data.edge_index, data.batch))).squeeze(-1)


# --------------------------------------------------------------------------- raster, SSIM, loss, metrics
def rasterize(v, data):
    """Element values [N_total] -> image [B,1,R,R] and domain mask [B,1,R,R]."""
    idx = data.rast.view(-1, R * R)
    m = idx >= 0
    img = torch.where(m, v[(idx.clamp(min=0) + data.ptr[:-1, None])], torch.zeros((), dtype=v.dtype, device=v.device))
    return img.view(-1, 1, R, R), m.view(-1, 1, R, R).to(v.dtype)


def _gauss(device, dtype, size=11, sigma=1.5):
    g = torch.exp(-((torch.arange(size, device=device, dtype=dtype) - size // 2) ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim(a, b, m, data_range):
    """Mean SSIM per image over 11x11 windows lying fully inside the body (outside pixels ignored)."""
    w = _gauss(a.device, a.dtype)
    mu_a, mu_b = F.conv2d(a, w), F.conv2d(b, w)
    saa = F.conv2d(a * a, w) - mu_a ** 2
    sbb = F.conv2d(b * b, w) - mu_b ** 2
    sab = F.conv2d(a * b, w) - mu_a * mu_b
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
    inside = (F.conv2d(m, torch.full_like(w, 1.0 / w.numel())) > 0.999).to(a.dtype)
    return (s * inside).sum((1, 2, 3)) / inside.sum((1, 2, 3)).clamp(min=1)


class HybridLoss(nn.Module):
    """alpha * pixel + (1 - alpha) * (1 - SSIM); pixel = MSE or L1 on element values."""

    def __init__(self, alpha, pix, data_range):
        super().__init__()
        self.alpha, self.pix, self.dr = alpha, pix, data_range

    def forward(self, pred, data):
        pix = F.mse_loss(pred, data.y) if self.pix == "mse" else F.l1_loss(pred, data.y)
        if self.alpha >= 1.0:
            return pix
        (a, m), (b, _) = rasterize(pred, data), rasterize(data.y, data)
        return self.alpha * pix + (1 - self.alpha) * (1 - ssim(a, b, m, self.dr).mean())


@torch.no_grad()
def per_sample_metrics(pred, data, data_range, peak):
    """RMSE, MAE, PSNR on element values (peak = max conductivity) and masked raster SSIM."""
    e = pred - data.y
    mse = scatter(e * e, data.batch, reduce="mean")
    mae = scatter(e.abs(), data.batch, reduce="mean")
    rmse = mse.sqrt()
    (a, m), (b, _) = rasterize(pred, data), rasterize(data.y, data)
    return dict(rmse=rmse, mae=mae, psnr=20 * torch.log10(peak / rmse.clamp(min=1e-12)),
                ssim=ssim(a, b, m, data_range))
