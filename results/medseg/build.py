"""Gather the medical segmentation results of the Jeveration runs in RUNS into data.json, thumbs/<dataset>.json and
index.html.

Usage, from the Jeveration root:
    .venv/bin/python results/medseg/build.py
Needs runs/<run>/test/<dataset>/{metrics.csv,preds/} from medseg.evaluate for every run and results/medseg/reference/<dataset>/
metrics.csv from score_reference.py. index.html is template.html with the data inlined; the thumbnail files are
published beside it.

Thumbnails: per test case the input image as a JPEG data URI, and the ground truth and each model's prediction as
grayscale PNG data URIs holding label * 64, so the page reads labels back exactly from the red channel.
"""
import argparse
import base64
import csv
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
XTINY = ROOT.parent / "xtinyunet/data/nnUNet_results/nnunet"
DATASETS = [("busbra", "BUS-BRA", "breast ultrasound"), ("echonet", "EchoNet-Dynamic", "echocardiography, LV"),
            ("isic2018", "ISIC 2018", "dermoscopy"), ("fives", "FIVES", "fundus, retinal vessels")]
XTINY_PREDS = {
    "busbra": "Dataset301_busbra/nnUNetTrainer__nnUNetPlans__2d_tiny8/fold_0/test/Dataset301_busbra/preds",
    "echonet": "Dataset302_EchoNet-Dynamic/nnUNetTrainer__nnUNetPlans__2d_tiny8/fold_0/test/Dataset302_EchoNet-Dynamic/preds",
    "isic2018": "Dataset300_isic2018/nnUNetTrainer__nnUNetPlans__2d_tiny8/fold_0/test/Dataset300_isic2018/preds",
    "fives": "Dataset309_FIVES/nnUNetTrainer__nnUNetPlans__2d_xtiny8/fold_0/test/Dataset309_FIVES/preds",
}
# xTinyU-Net width 8 parameters and FLOPs per patch, from FRRN's results/resstream/data.json (torch FlopCounterMode on
# each dataset's 2d patch). Jeveration's FLOPs are an estimate: 2 x (language-model and LoRA weights) x ~910 tokens plus
# 2 x vision-tower weights x 1728 patches, for one 576x768 image.
COST = {
    "jeveration": {"params": 5.03e9, "trainable": 4.91e8, "flops": 8.5e12},
    "xtiny": {"params": {"busbra": 20244, "echonet": 13728, "isic2018": 20388, "fives": 20388},
              "flops": {"busbra": 844592640, "echonet": 85964032, "isic2018": 469323776, "fives": 469323776}},
}
SIZE = 256
# Jeveration runs, first one the page's headline model: (run, label, short label, colour, extra trainable parameters)
RUNS = [
    ("jev_med_skip16", "Jeveration + 16 px skip", "Jev + skip", "var(--s1)", 2.10e6),
    ("jev_med_13h", "Jeveration", "Jeveration", "var(--s2)", 0),
]


def read_metrics(path):
    rows = [r for r in csv.DictReader(open(path)) if r["image_id"] != "MEAN"]
    f = lambda v: None if v in ("", "nan") else (float(v) if math.isfinite(float(v)) else "inf")
    return {r["image_id"]: {k: f(r[k]) for k in ("dice", "hd95", "masd")} for r in rows}


def summary(cases):
    out = {}
    for k in ("dice", "hd95", "masd"):
        vals = [c[k] for c in cases.values() if c[k] is not None]
        fin = [v for v in vals if v != "inf"]
        out[k] = sum(fin) / len(fin) if fin else None
        out[k + "_inf"] = len(vals) - len(fin)
    return out


def encode(arr, fmt, quality=None):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, fmt, **({"quality": quality} if quality else {"optimize": True}))
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def load_image(name, case):
    d = ROOT / "data" / name / "imagesTs"
    chans = sorted(d.glob(f"{case}_000[0-9].png"))
    arrs = [np.asarray(Image.open(c).convert("L")) for c in chans]
    return np.stack(arrs, -1) if len(arrs) == 3 else arrs[0]


def thumbs(name, case_ids):
    pred_dirs = {r[0]: ROOT / "runs" / r[0] / "test" / name / "preds" for r in RUNS}
    pred_dirs["xtiny"] = XTINY / XTINY_PREDS[name]
    out = {}
    for case in case_ids:
        img = load_image(name, case)
        h, w = img.shape[:2]
        s = min(1, SIZE / max(h, w))
        size = (max(1, round(w * s)), max(1, round(h * s)))
        mask = lambda p: encode((np.asarray(Image.open(p).resize(size, Image.NEAREST)).astype(np.uint8) * 64), "PNG")
        entry = {"img": encode(np.asarray(Image.fromarray(img).resize(size, Image.BILINEAR)), "JPEG", 82),
                 "gt": mask(ROOT / "data" / name / "labelsTs" / f"{case}.png"), "pred": {}}
        for model, d in pred_dirs.items():
            if (d / f"{case}.png").exists():
                entry["pred"][model] = mask(d / f"{case}.png")
        out[case] = entry
    (HERE / "thumbs").mkdir(exist_ok=True)
    path = HERE / "thumbs" / f"{name}.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{name}: {len(out)} cases, {path.stat().st_size / 1e6:.1f} MB")


def curves(run):
    hist = list(csv.DictReader(open(ROOT / "runs" / run / "history.csv")))
    log = list(csv.DictReader(open(ROOT / "runs" / run / "train_log.csv")))
    names = [d[0] for d in DATASETS]
    val = {"step": [int(r["step"]) for r in hist], "mean_dice": [float(r["mean_dice"]) for r in hist],
           "mean_loss": [float(r["mean_loss"]) for r in hist]}
    for n in names:
        val[n + "_dice"] = [float(r[n + "_dice"]) for r in hist]
        val[n + "_loss"] = [float(r[n + "_loss"]) for r in hist]
    # the per-dataset train loss is that dataset's share of each batch, averaged over a 50-step window
    win, train = 50, {"step": []}
    for n in ["loss"] + [f"loss_{n}" for n in names]:
        train[n] = []
    for i in range(win - 1, len(log), 10):
        chunk = log[i - win + 1: i + 1]
        train["step"].append(int(log[i]["step"]))
        for k in train:
            if k == "step":
                continue
            vals = [float(r[k]) for r in chunk if r[k] not in ("", "nan")]
            train[k].append(round(sum(vals) / len(vals), 5) if vals else None)
    last = log[-1]
    meta = {"steps": int(last["step"]), "s_step": float(np.median([float(r["s_step"]) for r in log[10:]])),
            "s_compute": float(np.median([float(r["s_compute"]) for r in log[10:]])),
            "s_sync": float(np.median([float(r["s_sync"]) for r in log[10:]])),
            "mem": max(max(float(r["mem0_gb"]), float(r["mem1_gb"])) for r in log)}
    return val, train, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-thumbs", action="store_true")
    args = ap.parse_args()
    datasets = []
    for name, label, modality in DATASETS:
        per = {r[0]: read_metrics(ROOT / "runs" / r[0] / "test" / name / "metrics.csv") for r in RUNS}
        per["xtiny"] = read_metrics(HERE / "reference" / name / "metrics.csv")
        ids = sorted(set.intersection(*(set(c) for c in per.values())))
        datasets.append({"id": name, "label": label, "modality": modality, "case_ids": ids,
                         "models": {m: {"cases": {k: [c[i][k] for i in ids] for k in ("dice", "hd95", "masd")},
                                        **summary({i: c[i] for i in ids})} for m, c in per.items()}})
        if not args.no_thumbs:
            thumbs(name, ids)
    runs = {}
    for run, *_ in RUNS:
        val, train, meta = curves(run)
        meta["ckpt_step"] = json.loads((ROOT / "runs" / run / "test/summary.json").read_text())["step"]
        runs[run] = {"val": val, "train": train, "meta": meta}
    jev = COST["jeveration"]
    models = [{"id": r, "label": lab, "short": short, "color": col, "jev": True, "params": jev["params"] + extra,
               "trainable": jev["trainable"] + extra, "flops": jev["flops"]} for r, lab, short, col, extra in RUNS]
    models.append({"id": "xtiny", "label": "XTinyU-Net (width 8)", "short": "XTinyU-Net", "color": "var(--ref)",
                   "jev": False})
    data = {"primary": RUNS[0][0], "datasets": datasets, "cost": COST, "models": models, "runs": runs}
    (HERE / "data.json").write_text(json.dumps(data))
    html = (HERE / "template.html").read_text().replace("/*DATA*/null", json.dumps(data))
    (HERE / "index.html").write_text(html)
    print(f"index.html {len(html) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
