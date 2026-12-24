"""Quick self-checks: python test_eitgt.py  (CPU, a few seconds)."""
import torch
from torch_geometric.data import Batch, Data

from eitgt import EITGT, GraphResNet, GraphUNetEIT, R, HybridLoss, rasterize, ssim


def fake(n, m=8, k=4):
    rast = torch.randint(-1, n, (1, R * R))
    return Data(x=torch.randn(n, 1), u=torch.randn(1, m), pe=torch.randn(n, k), y=torch.rand(n) + 0.5,
                edge_index=torch.stack([torch.arange(n - 1), torch.arange(1, n)]), rast=rast)


torch.manual_seed(0)
a, b = fake(30), fake(50)

# 1) padding must not change a graph's output (the old EITGT ignored its padding mask)
m = EITGT(8, hidden=16, layers=2, heads=4, k=4).eval()
alone = m(Batch.from_data_list([a]))
together = m(Batch.from_data_list([a, b]))[:30]
assert torch.allclose(alone, together, atol=1e-5), (alone - together).abs().max()

# 2) rasterize picks the right element of the right graph
bb = Batch.from_data_list([a, b])
img, mask = rasterize(bb.y, bb)
j = (b.rast[0] >= 0).nonzero()[0, 0]
assert img[1, 0].view(-1)[j] == b.y[b.rast[0, j]] and mask[1, 0].view(-1)[j] == 1

# 3) SSIM(x, x) = 1 and SSIM drops for a different image
im = torch.rand(2, 1, R, R)
ones = torch.ones_like(im)
assert torch.allclose(ssim(im, im, ones, 1.0), torch.ones(2), atol=1e-5)
assert (ssim(im, torch.rand_like(im), ones, 1.0) < 0.5).all()

# 4) loss is finite and back-propagates for every model and ablation
for model in (EITGT(8, 16, 2, 4, 4), EITGT(8, 16, 2, 4, 4, use_noser=False, use_pe=False),
              GraphResNet(8, 16, 3), GraphUNetEIT(8, 16)):
    loss = HybridLoss(0.9, "mse", 0.5)(model(bb), bb)
    loss.backward()
    assert torch.isfinite(loss)
print("all checks passed")
