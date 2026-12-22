"""Residual U-Net: output = input + predicted correction."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Apply two convolutions with a residual shortcut."""
    def __init__(self, cin, cout):
        """Initialize the layers for this component."""
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.act = nn.GELU()
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        """Transform the input through the residual restoration layers."""
        return self.skip(x) + self.c2(self.act(self.c1(x)))


class ResUNet(nn.Module):
    """Restore tiles with a residual U-Net and skip connections."""
    def __init__(self, in_ch=3, base=48, depth=4):
        """Initialize the layers for this component."""
        super().__init__()
        chs = [base * 2 ** i for i in range(depth)]
        self.intro = nn.Conv2d(in_ch, chs[0], 3, padding=1)
        self.enc = nn.ModuleList()
        self.down = nn.ModuleList()
        prev = chs[0]
        for i, c in enumerate(chs):
            self.enc.append(ConvBlock(prev if i == 0 else chs[i], c))
            if i < depth - 1:
                self.down.append(nn.Conv2d(c, chs[i + 1], 2, 2))
        self.dec = nn.ModuleList()
        self.upc = nn.ModuleList()
        for i in range(depth - 1, 0, -1):
            self.upc.append(nn.Conv2d(chs[i], chs[i - 1], 3, padding=1))
            self.dec.append(ConvBlock(chs[i - 1] * 2, chs[i - 1]))
        self.out = nn.Conv2d(chs[0], in_ch, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.multiple = 2 ** (depth - 1)

    def forward(self, inp):
        """Transform the input through the residual restoration layers."""
        _, _, h, w = inp.shape
        ph, pw = (-h) % self.multiple, (-w) % self.multiple
        x_in = F.pad(inp, (0, pw, 0, ph), mode="reflect") if (ph or pw) else inp
        x = self.intro(x_in)
        skips = []
        for i, enc in enumerate(self.enc):
            x = enc(x)
            if i < len(self.down):
                skips.append(x)
                x = self.down[i](x)
        for upc, dec, skip in zip(self.upc, self.dec, reversed(skips)):
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = upc(x)
            x = dec(torch.cat([x, skip], dim=1))
        return (self.out(x) + x_in)[:, :, :h, :w]
