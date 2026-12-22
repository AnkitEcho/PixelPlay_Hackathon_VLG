"""Training losses aligned with the metric.

total = w_charb*Charbonnier + w_msssim*(1-MS-SSIM) + w_edge*Sobel-gradient + w_fft*FFT-L1
        + w_fsim*(1-FSIMc)      (the last term switches on late in training)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from metric import fsimc, msssim4


def charbonnier(a, b, eps=1e-3):
    """Compute a smooth, robust pixelwise absolute-error loss."""
    return torch.sqrt((a - b) ** 2 + eps * eps).mean()


class Sobel(nn.Module):
    """Compute horizontal and vertical gradients for each RGB channel."""
    def __init__(self):
        """Initialize the loss weights and required gradient filters."""
        super().__init__()
        kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        w = torch.stack([kx, kx.t()]).unsqueeze(1).repeat(3, 1, 1, 1)  # (6, 1, 3, 3), groups=3
        self.register_buffer("w", w)

    def forward(self, x):
        """Apply the fixed Sobel filters to each channel."""
        x = F.pad(x, (1, 1, 1, 1), mode="replicate")
        return F.conv2d(x, self.w, groups=3)


class RestorationLoss(nn.Module):
    """Combine pixel, structure, edge and frequency losses."""
    def __init__(self, w_charb=1.0, w_msssim=0.5, w_edge=0.2, w_fft=0.05, w_fsim=0.5, fsim_start=0.7):
        """Initialize the loss weights and required gradient filters."""
        super().__init__()
        self.w = dict(charb=w_charb, msssim=w_msssim, edge=w_edge, fft=w_fft, fsim=w_fsim)
        self.fsim_start = fsim_start
        self.sobel = Sobel()

    def forward(self, pred, target, progress=0.0):
        """pred, target: (B,3,H,W). progress in [0,1] = epoch / total epochs."""
        with torch.autocast(device_type=pred.device.type, enabled=False):
            pred, target = pred.float(), target.float()
            parts = {}
            parts["charb"] = charbonnier(pred, target)
            pc = pred.clamp(0, 1)  # piq requires inputs inside [0, 1]
            if self.w["msssim"] > 0:
                parts["msssim"] = 1.0 - msssim4(pc, target, reduction="mean")
            if self.w["edge"] > 0:
                parts["edge"] = charbonnier(self.sobel(pred), self.sobel(target))
            if self.w["fft"] > 0:
                fp = torch.view_as_real(torch.fft.rfft2(pred, norm="ortho"))
                ft = torch.view_as_real(torch.fft.rfft2(target, norm="ortho"))
                parts["fft"] = (fp - ft).abs().mean()
            if self.w["fsim"] > 0 and progress >= self.fsim_start:
                parts["fsim"] = 1.0 - fsimc(pc, target, reduction="mean")
            total = sum(self.w[k] * v for k, v in parts.items())
        # Keep diagnostics on-device; converting each component to Python floats here
        # forces a CUDA synchronization on every training batch.
        return total, parts
