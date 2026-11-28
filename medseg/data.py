"""Datasets in the nnU-Net raw layout under data/<name>/: imagesTr/<case>_000c.png (one file per channel), labelsTr/<case>.png.

Splits: fold 0 of data/<name>/splits_final.json for train/val, imagesTs/labelsTs for test. A dataset without a splits
file gets a seeded 80/20 split of imagesTr, stored in medseg/splits/<name>.json so every run uses the same one.
"""
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from jeveration import config

from .tasks import TASKS

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
SPLIT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits")


def cases(name, part):
    """case ids of a dataset's 'Tr' or 'Ts' folder"""
    return sorted(f[:-4] for f in os.listdir(os.path.join(ROOT, name, f"labels{part}")) if f.endswith(".png"))


def split(name, which):
    """case ids of 'train', 'val' or 'test'"""
    if which == "test":
        return cases(name, "Ts")
    path = os.path.join(ROOT, name, "splits_final.json")
    if os.path.exists(path):
        fold = json.load(open(path))[0]
    else:
        own = os.path.join(SPLIT_DIR, f"{name}.json")
        if not os.path.exists(own):
            ids = cases(name, "Tr")
            random.Random(0).shuffle(ids)
            n_val = round(0.2 * len(ids))
            os.makedirs(SPLIT_DIR, exist_ok=True)
            json.dump({"train": sorted(ids[n_val:]), "val": sorted(ids[:n_val])}, open(own, "w"), indent=1)
        fold = json.load(open(own))
    return sorted(fold[which])


def load_image(name, case, part):
    """-> uint8 [H, W, 3]; a one-channel image is repeated, a three-channel one is stacked from its channel files"""
    folder = os.path.join(ROOT, name, f"images{part}")
    chans = []
    c = 0
    while os.path.exists(p := os.path.join(folder, f"{case}_{c:04d}.png")):
        chans.append(np.asarray(Image.open(p).convert("L"), dtype=np.uint8))
        c += 1
    assert chans, f"no image for {name}/{case}"
    if len(chans) == 1:
        chans = chans * 3
    return np.stack(chans, -1)


def load_label(name, case, part):
    return np.asarray(Image.open(os.path.join(ROOT, name, f"labels{part}", f"{case}.png")), dtype=np.int64)


def to_model_input(image):
    """uint8 [H, W, 3] -> uint8 [576, 768, 3], resized as jeveration.dense.resize_for_vision does (bilinear)"""
    x = torch.from_numpy(image).permute(2, 0, 1)[None].float()
    x = F.interpolate(x, size=config.DENSE_INPUT_HW, mode="bilinear", align_corners=False)
    return x.round().clamp(0, 255).to(torch.uint8)[0].permute(1, 2, 0).contiguous()


class SegSet:
    """the samples of one split over several datasets: (dataset, case) pairs"""

    def __init__(self, names, which):
        self.which = which
        self.part = "Ts" if which == "test" else "Tr"
        self.items = {n: split(n, which) for n in names}

    def get(self, name, case, augment=False, rng=None):
        """-> dict(name, case, image uint8 [576, 768, 3], label int64 [H, W] at native size)"""
        image, label = load_image(name, case, self.part), load_label(name, case, self.part)
        if augment and TASKS[name].flip and rng.random() < 0.5:
            image, label = image[:, ::-1], label[:, ::-1]
        return {"name": name, "case": case, "image": to_model_input(np.ascontiguousarray(image)),
                "label": torch.from_numpy(np.ascontiguousarray(label))}

    def flat(self):
        return [(n, c) for n, cs in self.items.items() for c in cs]


class BalancedSampler:
    """infinite training draws: a dataset uniformly at random, then one of its cases"""

    def __init__(self, segset, seed):
        self.set, self.rng = segset, random.Random(seed)
        self.names = sorted(segset.items)

    def batch(self, n):
        out = []
        for _ in range(n):
            name = self.rng.choice(self.names)
            out.append(self.set.get(name, self.rng.choice(self.set.items[name]), augment=True, rng=self.rng))
        return out
