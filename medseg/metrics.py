"""Per-case segmentation metrics, computed as in xtinyunet's src/compute_metrics.py (the nnU-Net / xTinyU-Net results).

MONAI Dice (ignore_empty), symmetric HD95 and symmetric MASD over the foreground classes of each case; a dataset's
score is the NaN-mean over cases, written as a CSV with one row per case and a final MEAN row.
"""
import csv
import os
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
import torch
from monai.metrics import compute_average_surface_distance, compute_dice, compute_hausdorff_distance
from monai.networks.utils import one_hot


@dataclass(frozen=True)
class CaseMetrics:
    image_id: str
    dice: float
    hd95: float
    masd: float


def nanmean(x: Sequence[float]) -> float:
    arr = np.array(list(x), dtype=np.float64)
    if np.all(np.isnan(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def compute_case_metrics(pred_lbl: np.ndarray, gt_lbl: np.ndarray, num_classes: int,
                         device=torch.device("cpu"), ignore_empty: bool = True) -> Tuple[float, float, float]:
    """(dice, hd95, masd), each the mean over the foreground classes"""
    if pred_lbl.shape != gt_lbl.shape:
        raise ValueError(f"Pred/GT shape mismatch: {pred_lbl.shape} vs {gt_lbl.shape}")
    pred_t = torch.as_tensor(pred_lbl, dtype=torch.long, device=device).unsqueeze(0).unsqueeze(0)
    gt_t = torch.as_tensor(gt_lbl, dtype=torch.long, device=device).unsqueeze(0).unsqueeze(0)
    pred_oh = one_hot(pred_t, num_classes=num_classes).to(torch.float32)
    gt_oh = one_hot(gt_t, num_classes=num_classes).to(torch.float32)
    dice_pc = compute_dice(pred_oh, gt_oh, include_background=False, ignore_empty=ignore_empty)
    hd95_pc = compute_hausdorff_distance(pred_oh, gt_oh, include_background=False, percentile=95, directed=False)
    asd_pc = compute_average_surface_distance(pred_oh, gt_oh, include_background=False, symmetric=True)
    vals = [m.detach().cpu().numpy().reshape(-1) for m in (dice_pc, hd95_pc, asd_pc)]
    return tuple(nanmean(v) for v in vals)


def case_dice(pred_lbl, gt_lbl, num_classes, ignore_empty=True):
    """the Dice of compute_case_metrics alone (no surface distances), for validation during training"""
    pred_oh = one_hot(torch.as_tensor(pred_lbl, dtype=torch.long)[None, None], num_classes=num_classes).float()
    gt_oh = one_hot(torch.as_tensor(gt_lbl, dtype=torch.long)[None, None], num_classes=num_classes).float()
    return nanmean(compute_dice(pred_oh, gt_oh, include_background=False, ignore_empty=ignore_empty).numpy().reshape(-1))


def save_csv(rows: List[CaseMetrics], out_csv_path: str, add_aggregate_rows: bool = True) -> None:
    os.makedirs(os.path.dirname(out_csv_path) or ".", exist_ok=True)

    def fmt(x):
        return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.6f}"

    with open(out_csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "dice", "hd95", "masd"])
        w.writeheader()
        for r in rows:
            w.writerow({"image_id": r.image_id, "dice": fmt(r.dice), "hd95": fmt(r.hd95), "masd": fmt(r.masd)})
        if add_aggregate_rows and rows:
            w.writerow({"image_id": "MEAN", "dice": fmt(nanmean(r.dice for r in rows)),
                        "hd95": fmt(nanmean(r.hd95 for r in rows)), "masd": fmt(nanmean(r.masd for r in rows))})


def save_violin_plot(rows: List[CaseMetrics], out_path: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = [np.array([getattr(r, k) for r in rows], dtype=np.float64) for k in ("dice", "hd95", "masd")]
    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    for axis, values, label in zip(axes, data, ["Dice", "HD95", "MASD"]):
        values = values[np.isfinite(values)]
        if len(values):
            parts = axis.violinplot(values, showmeans=True, showextrema=True)
            for pc in parts.get("bodies", []):
                pc.set_alpha(0.6)
        else:
            axis.text(0.5, 0.5, "No finite values", ha="center", va="center", transform=axis.transAxes)
        axis.set_xticks([])
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle(title)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    figure.tight_layout()
    figure.savefig(out_path, dpi=200)
    plt.close(figure)


def score_folder(pred_dir, gt_dir, num_classes, out_csv, plot_path=None, title=""):
    """score every prediction PNG that has a label of the same name -> list of CaseMetrics (also written to out_csv)"""
    from PIL import Image
    stems = sorted(set(f[:-4] for f in os.listdir(pred_dir) if f.endswith(".png"))
                   & set(f[:-4] for f in os.listdir(gt_dir) if f.endswith(".png")))
    assert stems, f"no matching PNGs between {pred_dir} and {gt_dir}"
    rows = []
    for s in stems:
        pred = np.array(Image.open(os.path.join(pred_dir, s + ".png"))).astype(np.int64)
        gt = np.array(Image.open(os.path.join(gt_dir, s + ".png"))).astype(np.int64)
        rows.append(CaseMetrics(s, *compute_case_metrics(pred, gt, num_classes)))
    save_csv(rows, out_csv)
    if plot_path:
        save_violin_plot(rows, plot_path, title)
    return rows
