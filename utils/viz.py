"""Plotting helpers for notebooks (matplotlib is imported lazily)."""
import numpy as np


def show_triplets(inputs, preds, targets, scores=None, n=6, title=None):
    """Rows of  input | prediction | target | |pred-target|. Arrays are uint8 (N, H, W, 3)."""
    import matplotlib.pyplot as plt
    n = min(n, len(inputs))
    fig, axes = plt.subplots(n, 4, figsize=(10, 2.6 * n))
    axes = np.atleast_2d(axes)
    for i in range(n):
        diff = np.abs(preds[i].astype(np.int16) - targets[i].astype(np.int16)).astype(np.uint8)
        for j, (im, name) in enumerate(zip([inputs[i], preds[i], targets[i], diff * 4],
                                           ["input (stage2)", "prediction", "target (stage1)", "|diff| x4"])):
            axes[i, j].imshow(np.clip(im, 0, 255).astype(np.uint8))
            axes[i, j].axis("off")
            t = name if i > 0 else name
            if j == 1 and scores is not None:
                t += f"  {scores[i]:.3f}"
            axes[i, j].set_title(t, fontsize=8)
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def edge_overlay(pred, target):
    """RGB image: Sobel edges of target in red, of prediction in green (yellow = agreement)."""
    import cv2
    def edges(a):
        """Extract normalized gradient magnitudes from an RGB image."""
        g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
        e = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
        return np.clip(e / (e.max() + 1e-6) * 2, 0, 1)
    out = np.zeros(pred.shape, np.float32)
    out[..., 0] = edges(target)
    out[..., 1] = edges(pred)
    return (out * 255).astype(np.uint8)


def show_inputs(arr, n=12, cols=6, title="inputs"):
    """Unannotated grid of images (e.g. to look at test inputs yourself)."""
    import matplotlib.pyplot as plt
    n = min(n, len(arr))
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(2.4 * cols, 2.4 * rows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for i in range(n):
        np.atleast_1d(axes).ravel()[i].imshow(arr[i])
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()
