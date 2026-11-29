"""Test-set evaluation of a trained run: label PNGs at each label's native size, then Dice / HD95 / MASD per case.

    python -m medseg.evaluate --run jev_med [--ckpt best.pt] [--gpus 2 --split-layer 14]

Writes runs/<run>/test/<dataset>/preds/<case>.png, metrics.csv (per case + MEAN), metrics_violin.png and a few
overlays, and runs/<run>/test/summary.json with every dataset's MEAN row.
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image

from .data import ROOT, SegSet
from .metrics import nanmean, score_folder
from .model import SegModel, local_devices, upsample_to
from .tasks import NUM_CLASSES, TASKS
from .train import RUNS


def overlay(image, pred, label):
    """uint8 [H, W, 3] image with prediction (red) and label outline (green)"""
    out = image.astype(np.float32).copy()
    out[pred == 1] = 0.55 * out[pred == 1] + 0.45 * np.array([230, 40, 40])
    edge = label.astype(bool) & ~(np.roll(label, 1, 0).astype(bool) & np.roll(label, -1, 0).astype(bool)
                                   & np.roll(label, 1, 1).astype(bool) & np.roll(label, -1, 1).astype(bool))
    out[edge] = [40, 220, 40]
    return out.astype(np.uint8)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--weights", default="weights/jeveration.pt")
    ap.add_argument("--datasets", default=",".join(TASKS))
    ap.add_argument("--gpus", type=int, choices=(1, 2), default=2, help="GPUs the model is spread over")
    ap.add_argument("--split-layer", type=int, default=16, help="first backbone layer on the second GPU")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--overlays", type=int, default=6)
    a = ap.parse_args()
    run_dir = os.path.join(RUNS, a.run)
    skip16 = json.load(open(os.path.join(run_dir, "args.json"))).get("skip16", False)
    model = SegModel(a.weights, a.split_layer, *local_devices(a.gpus), skip16=skip16).eval()
    ck = torch.load(os.path.join(run_dir, a.ckpt), map_location="cpu", weights_only=False)
    params = dict(model.trainable())
    assert set(ck["ema"]) == set(params), "checkpoint and model disagree on the trainable parameters"
    for n, p in params.items():
        p.copy_(ck["ema"][n].to(p.device, p.dtype))
    print(f"{a.ckpt}: EMA weights of step {ck['step']}", flush=True)

    names = a.datasets.split(",")
    test = SegSet(names, "test")
    summary = {"ckpt": a.ckpt, "step": ck["step"]}
    for name in names:
        out = os.path.join(run_dir, "test", name)
        pred_dir = os.path.join(out, "preds")
        os.makedirs(pred_dir, exist_ok=True)
        cs = test.items[name]
        shown = 0
        for k in range(0, len(cs), a.batch):
            batch = [test.get(name, c) for c in cs[k:k + a.batch]]
            logits = model(torch.stack([b["image"] for b in batch]), [name] * len(batch))
            for i, b in enumerate(batch):
                pred = upsample_to(logits[i], b["label"].shape).argmax(0).cpu().numpy().astype(np.uint8)
                Image.fromarray(pred).save(os.path.join(pred_dir, f"{b['case']}.png"))
                if shown < a.overlays:
                    from .data import load_image
                    img = load_image(name, b["case"], "Ts")
                    Image.fromarray(overlay(img, pred, b["label"].numpy())).save(
                        os.path.join(out, f"overlay_{b['case']}.png"))
                    shown += 1
        rows = score_folder(pred_dir, os.path.join(ROOT, name, "labelsTs"), NUM_CLASSES,
                            os.path.join(out, "metrics.csv"), os.path.join(out, "metrics_violin.png"),
                            f"{name} (Ts) - Dice / HD95 / MASD")
        summary[name] = {"n": len(rows), "dice": nanmean(r.dice for r in rows),
                         "hd95": nanmean(r.hd95 for r in rows), "masd": nanmean(r.masd for r in rows)}
        print(f"{name}: n={len(rows)} Dice {100 * summary[name]['dice']:.2f}  HD95 {summary[name]['hd95']:.2f}  "
              f"MASD {summary[name]['masd']:.2f}", flush=True)
    json.dump(summary, open(os.path.join(run_dir, "test", "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
