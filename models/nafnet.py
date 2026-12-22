"""NAFNet (Chen et al., 2022) re-implemented from scratch, with a global residual:
output = input + predicted correction, which keeps the result pixel-aligned with the input."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """Normalize channels independently at each spatial location."""
    def __init__(self, c, eps=1e-6):
        """Initialize the layers and parameters for this component."""
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        """Apply this component to the input features."""
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / torch.sqrt(var + self.eps)
        return y * self.weight[None, :, None, None] + self.bias[None, :, None, None]


class SimpleGate(nn.Module):
    """Multiply two channel groups to form a nonlinear gate."""
    def forward(self, x):
        """Apply this component to the input features."""
        a, b = x.chunk(2, dim=1)
        return a * b


class NAFBlock(nn.Module):
    """Combine gated depthwise convolution and channel attention with residual paths."""
    def __init__(self, c, dw_expand=2, ffn_expand=2):
        """Initialize the layers and parameters for this component."""
        super().__init__()
        dw = c * dw_expand
        ffn = c * ffn_expand
        self.norm1 = LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, dw, 1)
        self.conv2 = nn.Conv2d(dw, dw, 3, padding=1, groups=dw)
        self.sg = SimpleGate()
        # simplified channel attention: global pooling gives every pixel image-wide context
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw // 2, dw // 2, 1))
        self.conv3 = nn.Conv2d(dw // 2, c, 1)
        self.norm2 = LayerNorm2d(c)
        self.conv4 = nn.Conv2d(c, ffn, 1)
        self.conv5 = nn.Conv2d(ffn // 2, c, 1)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp):
        """Apply this component to the input features."""
        x = self.norm1(inp)
        x = self.conv2(self.conv1(x))
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        y = inp + x * self.beta
        x = self.conv4(self.norm2(y))
        x = self.conv5(self.sg(x))
        return y + x * self.gamma


class NAFNet(nn.Module):
    """Restore an image using a multiscale encoder and decoder."""
    def __init__(self, in_ch=3, width=32, enc_blocks=(2, 2, 4, 8), mid_blocks=8, dec_blocks=(2, 2, 2, 2)):
        """Initialize the layers and parameters for this component."""
        super().__init__()
        assert len(enc_blocks) == len(dec_blocks)
        self.intro = nn.Conv2d(in_ch, width, 3, padding=1)
        self.ending = nn.Conv2d(width, in_ch, 3, padding=1)
        nn.init.zeros_(self.ending.weight)   # start as identity mapping
        nn.init.zeros_(self.ending.bias)

        self.encoders, self.downs = nn.ModuleList(), nn.ModuleList()
        self.decoders, self.ups = nn.ModuleList(), nn.ModuleList()
        ch = width
        for n in enc_blocks:
            self.encoders.append(nn.Sequential(*[NAFBlock(ch) for _ in range(n)]))
            self.downs.append(nn.Conv2d(ch, ch * 2, 2, 2))
            ch *= 2
        self.middle = nn.Sequential(*[NAFBlock(ch) for _ in range(mid_blocks)])
        for n in dec_blocks:
            self.ups.append(nn.Sequential(nn.Conv2d(ch, ch * 2, 1, bias=False), nn.PixelShuffle(2)))
            ch //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(ch) for _ in range(n)]))
        self.multiple = 2 ** len(enc_blocks)

    def forward(self, inp):
        """Apply this component to the input features."""
        _, _, h, w = inp.shape
        ph = (-h) % self.multiple
        pw = (-w) % self.multiple
        x_in = F.pad(inp, (0, pw, 0, ph), mode="reflect") if (ph or pw) else inp
        x = self.intro(x_in)
        skips = []
        for enc, down in zip(self.encoders, self.downs):
            x = enc(x)
            skips.append(x)
            x = down(x)
        x = self.middle(x)
        for dec, up, skip in zip(self.decoders, self.ups, reversed(skips)):
            x = up(x) + skip
            x = dec(x)
        x = self.ending(x) + x_in
        return x[:, :, :h, :w]
