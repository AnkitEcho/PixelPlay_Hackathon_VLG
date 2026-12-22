"""Compact three-stage MPRNet-style model for RGB image restoration.

The stages progressively refine a residual image estimate and pass learned
features forward. Input/output use NCHW floats in [0, 1], matching the other
PixelPlay models.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CAB(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.attn = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, hidden, 1),
                                  nn.GELU(), nn.Conv2d(hidden, channels, 1), nn.Sigmoid())

    def forward(self, x):
        r = self.body(x)
        return x + r * self.attn(r)


class Encoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.e1 = nn.Sequential(CAB(width), CAB(width))
        self.d1 = nn.Conv2d(width, width * 2, 2, 2)
        self.e2 = nn.Sequential(CAB(width * 2), CAB(width * 2))
        self.d2 = nn.Conv2d(width * 2, width * 4, 2, 2)
        self.mid = nn.Sequential(CAB(width * 4), CAB(width * 4))

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(self.d1(a))
        c = self.mid(self.d2(b))
        return a, b, c


class Decoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.u2 = nn.Conv2d(width * 4, width * 2, 3, padding=1)
        self.b2 = nn.Sequential(CAB(width * 2), CAB(width * 2))
        self.u1 = nn.Conv2d(width * 2, width, 3, padding=1)
        self.b1 = nn.Sequential(CAB(width), CAB(width))
        self.out = nn.Conv2d(width, 3, 3, padding=1)

    def forward(self, feats):
        a, b, c = feats
        x = F.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False)
        x = self.b2(self.u2(x) + b)
        x = F.interpolate(x, size=a.shape[-2:], mode="bilinear", align_corners=False)
        x = self.b1(self.u1(x) + a)
        return x, self.out(x)


class Stage(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.enc = Encoder(width)
        self.dec = Decoder(width)
        self.fuse = nn.Conv2d(width, width, 1)
        self.sam = nn.Sequential(nn.Conv2d(width, width, 1), nn.Sigmoid())

    def forward(self, x, prior=None):
        feats = self.enc(x)
        high, residual = self.dec(feats)
        if prior is not None:
            high = high + self.fuse(prior) * self.sam(high)
            residual = residual + 0.1 * F.interpolate(self.fuse(prior), size=residual.shape[-2:],
                                                        mode="bilinear", align_corners=False)[:, :3]
        return high, residual


class MPRNet(nn.Module):
    """Three progressive restoration stages with feature exchange and global residual."""
    def __init__(self, in_ch=3, width=24):
        super().__init__()
        self.intro = nn.Conv2d(in_ch, width, 3, padding=1)
        self.stages = nn.ModuleList([Stage(width) for _ in range(3)])
        self.refine = nn.Conv2d(3, 3, 3, padding=1)
        nn.init.zeros_(self.refine.weight)
        nn.init.zeros_(self.refine.bias)

    def forward(self, inp):
        _, _, h, w = inp.shape
        pad_h, pad_w = (-h) % 4, (-w) % 4
        x = F.pad(inp, (0, pad_w, 0, pad_h), mode="reflect") if pad_h or pad_w else inp
        feat = self.intro(x)
        estimate = x
        prior = None
        for stage in self.stages:
            stage_feat, correction = stage(feat, prior)
            estimate = estimate + correction
            prior = stage_feat
            feat = feat + stage_feat
        out = estimate + self.refine(estimate - x)
        return out[:, :, :h, :w]
