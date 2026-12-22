import copy

import torch


class EMA:
    """Exponential moving average of model weights (with a short warm-up of the decay)."""

    def __init__(self, model, decay: float = 0.999):
        """Create a frozen copy of the model for averaged weights."""
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model) -> None:
        """Update the averaged weights from the current model."""
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        msd = model.state_dict()
        ema_sd = self.module.state_dict()
        # foreach dispatch reduces the many tiny CUDA launches from per-tensor EMA updates.
        fp_ema, fp_model, exact_ema, exact_model = [], [], [], []
        for k, v in ema_sd.items():
            if v.dtype.is_floating_point:
                fp_ema.append(v); fp_model.append(msd[k].detach())
            else:
                exact_ema.append(v); exact_model.append(msd[k])
        if fp_ema:
            torch._foreach_mul_(fp_ema, d)
            torch._foreach_add_(fp_ema, fp_model, alpha=1 - d)
        if exact_ema:
            torch._foreach_copy_(exact_ema, exact_model)

    def state_dict(self):
        """Return the averaged weights and update count."""
        return {"module": self.module.state_dict(), "updates": self.updates}

    def load_state_dict(self, sd):
        """Restore the averaged weights and update count."""
        self.module.load_state_dict(sd["module"])
        self.updates = sd["updates"]
