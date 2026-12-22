from .nafnet import NAFNet
from .unet import ResUNet
from .mprnet import MPRNet


def build_model(cfg):
    if cfg.model == "nafnet":
        return NAFNet(width=cfg.width, enc_blocks=tuple(cfg.enc_blocks),
                      mid_blocks=cfg.mid_blocks, dec_blocks=tuple(cfg.dec_blocks))
    if cfg.model == "unet":
        return ResUNet(base=cfg.unet_base, depth=cfg.unet_depth)
    if cfg.model == "mprnet":
        return MPRNet(width=cfg.mpr_width)
    raise ValueError(f"unknown model '{cfg.model}'")
