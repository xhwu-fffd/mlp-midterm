from pathlib import Path

import numpy as np


# Colormap for up to 8 classes (Stanford Background)
SEG_PALETTE_8 = np.array(
    [
        [128, 128, 128],  # 0 sky
        [128, 200, 0],    # 1 tree
        [128, 64, 128],   # 2 road
        [200, 200, 0],    # 3 grass
        [0, 128, 200],    # 4 water
        [200, 50, 50],    # 5 building
        [80, 64, 64],     # 6 mountain
        [220, 20, 60],    # 7 foreground
    ],
    dtype=np.uint8,
)


def colorize_mask(mask: np.ndarray, palette: np.ndarray = SEG_PALETTE_8) -> np.ndarray:
    """mask: (H,W) int. Returns (H,W,3) uint8 RGB. ignore (255) → black."""
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    valid = (mask >= 0) & (mask < len(palette))
    rgb[valid] = palette[mask[valid]]
    return rgb


def overlay_mask(image: np.ndarray, mask: np.ndarray, alpha: float = 0.5,
                 palette: np.ndarray = SEG_PALETTE_8) -> np.ndarray:
    """image: (H,W,3) uint8 RGB; mask: (H,W) int."""
    color_mask = colorize_mask(mask, palette)
    out = (image.astype(np.float32) * (1 - alpha) + color_mask.astype(np.float32) * alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    out_path: str | Path,
    normalize: bool = True,
    figsize: tuple[int, int] | None = None,
) -> None:
    """Save confusion matrix heatmap. For >50 classes, omits text annotations."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    n = len(class_names)
    if figsize is None:
        figsize = (max(8, n // 6), max(7, n // 6))
    cm_disp = cm.astype(np.float64)
    if normalize:
        row_sum = cm_disp.sum(axis=1, keepdims=True)
        cm_disp = np.divide(cm_disp, row_sum, out=np.zeros_like(cm_disp), where=row_sum > 0)

    plt.figure(figsize=figsize)
    annot = (n <= 30)
    sns.heatmap(
        cm_disp,
        annot=annot,
        fmt=".2f" if normalize else ".0f",
        cmap="Blues",
        xticklabels=class_names if n <= 50 else False,
        yticklabels=class_names if n <= 50 else False,
        cbar=True,
        square=True,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Ground Truth")
    plt.title("Confusion Matrix" + (" (row-normalized)" if normalize else ""))
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def topk_confused_pairs(cm: np.ndarray, class_names: list[str], topk: int = 10
                        ) -> list[tuple[str, str, int]]:
    """Returns list of (true_class, pred_class, count) for the top-k off-diagonal cells."""
    cm = cm.copy()
    np.fill_diagonal(cm, 0)
    flat = np.argsort(cm.ravel())[::-1][:topk]
    out = []
    for idx in flat:
        i, j = divmod(int(idx), cm.shape[1])
        out.append((class_names[i], class_names[j], int(cm[i, j])))
    return out
