"""
Loss functions for EIT conductivity reconstruction.

HybridMSESSIMLoss  —  alpha * MSE  +  (1 - alpha) * (1 - SSIM)
    Used for EIT-GT training (default alpha = 0.90).
    MSE drives point-wise conductivity accuracy; the SSIM term acts as a
    structural regulariser that preserves tissue boundaries and regional
    contrast at spatial scales that are invisible to element-wise losses.

L1SSIMLoss         —  alpha * L1  +  (1 - alpha) * (1 - SSIM)
    Variant using L1 instead of MSE; included for baseline experiments.
"""

import numpy as np
import torch
import torch.nn as nn
from torchmetrics.image import StructuralSimilarityIndexMeasure


class HybridMSESSIMLoss(nn.Module):
    """
    Hybrid MSE + SSIM loss as described in the EIT-GT paper (Eq. 10).

    The conductivity predictions on the FEM mesh are rasterised onto a square
    grid before SSIM is evaluated. If the element count does not permit an
    exact square reshape, the loss degrades gracefully to pure MSE.

    Args:
        alpha:      Weight of the MSE term. Must be in (0, 1].
                    alpha = 1.0 reduces to pure MSE.
        data_range: Dynamic range of the normalised conductivity map,
                    used to scale the SSIM stabilising constants.
        device:     Computation device.
    """

    def __init__(
        self,
        alpha: float = 0.90,
        data_range: float = 1.0,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = alpha
        self.mse = nn.MSELoss()
        self.ssim = StructuralSimilarityIndexMeasure(
            data_range=data_range
        ).to(device)
        self.device = device

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the hybrid loss.

        Args:
            pred:   Predicted conductivity values, shape [N_elem] or [B, N_elem].
            target: Ground-truth conductivity values, same shape as pred.

        Returns:
            Scalar loss tensor.
        """
        loss_mse = self.mse(pred, target)

        if self.alpha == 1.0:
            return loss_mse

        # Attempt to rasterise to [B, 1, H, H] for SSIM
        n = pred.shape[-1]
        h = int(np.sqrt(n))
        if h * h != n:
            # Non-square element count — fall back to MSE only
            return loss_mse

        pred_img = pred.view(-1, 1, h, h).to(self.device)
        tgt_img = target.view(-1, 1, h, h).to(self.device)
        loss_ssim = 1.0 - self.ssim(pred_img, tgt_img)

        return self.alpha * loss_mse + (1.0 - self.alpha) * loss_ssim


class L1SSIMLoss(nn.Module):
    """
    Hybrid L1 + SSIM loss (alternative to HybridMSESSIMLoss).

    Args:
        alpha:      Weight of the L1 term. Must be in (0, 1].
        data_range: Dynamic range for SSIM.
        device:     Computation device.
    """

    def __init__(
        self,
        alpha: float = 0.85,
        data_range: float = 3.0,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.l1 = nn.L1Loss()
        self.ssim = StructuralSimilarityIndexMeasure(
            data_range=data_range
        ).to(device)
        self.device = device

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        loss_l1 = self.l1(pred, target)

        n = pred.shape[-1]
        h = int(np.sqrt(n))
        if h * h != n:
            return loss_l1

        pred_img = pred.view(-1, 1, h, h).to(self.device)
        tgt_img = target.view(-1, 1, h, h).to(self.device)
        loss_ssim = 1.0 - self.ssim(pred_img, tgt_img)

        return self.alpha * loss_l1 + (1.0 - self.alpha) * loss_ssim
