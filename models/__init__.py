from .nafnet import NAFNet
from .unet import ResUNet


def build_model(cfg):
    """Construct the restoration architecture selected by the configuration."""
    if cfg.model == "nafnet":
        return NAFNet(width=cfg.width, enc_blocks=tuple(cfg.enc_blocks),
                      mid_blocks=cfg.mid_blocks, dec_blocks=tuple(cfg.dec_blocks))
    if cfg.model == "unet":
        return ResUNet(base=cfg.unet_base, depth=cfg.unet_depth)
    raise ValueError(f"unknown model '{cfg.model}'")
