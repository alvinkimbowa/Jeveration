"""Train Jeveration's dense path on several segmentation datasets, data parallel over machines, each machine's copy of
the model split over its two GPUs (model.py).

One process per machine. After each optimizer step's gradient accumulation the trainable gradients are averaged over
the machines with a single gloo all_reduce of one CPU buffer; every machine then applies the same AdamW update, so the
copies stay identical. Rank 0 writes logs, validation results and checkpoints into runs/<run>/.

    RANK=0 WORLD_SIZE=3 MASTER_ADDR=192.168.2.1 MASTER_PORT=29511 GLOO_SOCKET_IFNAME=eno1np0 \
        python -m medseg.train --run jev_med --split-layer 14 --steps 1700
"""
import argparse
import csv
import json
import math
import os
import random
import time
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from .data import BalancedSampler, SegSet
from .metrics import case_dice
from .model import SegModel, upsample_to
from .tasks import NUM_CLASSES, TASKS

RUNS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--datasets", default=",".join(TASKS))
    ap.add_argument("--weights", default="weights/jeveration.pt")
    ap.add_argument("--split-layer", type=int, default=16, help="first backbone layer on the second GPU")
    ap.add_argument("--steps", type=int, default=1700, help="optimizer steps")
    ap.add_argument("--per-machine-batch", type=int, default=16)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5, help="LoRA, spatial queries, dense_q_vis")
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--val-every", type=int, default=150)
    ap.add_argument("--val-limit", type=int, default=0, help="cases per dataset in validation, 0: all")
    ap.add_argument("--ckpt-minutes", type=float, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--checksum", action="store_true", help="compare parameters across machines after every step")
    return ap.parse_args()


def lr_scale(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


class Dist:
    """collectives over the machines: gloo when every machine can reach every other, else through a hub (hub.py,
    selected by HUB_RANK)"""

    def __init__(self):
        self.rank = int(os.environ.get("RANK", 0))
        self.world = int(os.environ.get("WORLD_SIZE", 1))
        self.hub = None
        if self.world > 1 and "HUB_RANK" in os.environ:
            from .hub import HubComm
            self.hub = HubComm(self.rank, self.world, int(os.environ["HUB_RANK"]))
        elif self.world > 1:
            dist.init_process_group("gloo", rank=self.rank, world_size=self.world, timeout=timedelta(minutes=30))

    def all_reduce(self, t):
        if self.hub:
            return self.hub.all_reduce(t)
        if self.world > 1:
            dist.all_reduce(t)
        return t

    def broadcast(self, t):
        if self.hub:
            return self.hub.broadcast(t)
        if self.world > 1:
            dist.broadcast(t, 0)
        return t

    def gather(self, obj):
        if self.hub:
            return self.hub.gather(obj)
        if self.world == 1:
            return [obj]
        out = [None] * self.world
        dist.all_gather_object(out, obj)
        return out

    def barrier(self):
        if self.hub:
            self.hub.barrier()
        elif self.world > 1:
            dist.barrier()

    def close(self):
        if self.hub:
            self.hub.close()
        elif self.world > 1:
            dist.destroy_process_group()


class GradSync:
    """the trainable gradients flattened into one pinned CPU buffer, averaged over machines in one all_reduce"""

    def __init__(self, params, d, clip):
        self.params, self.d, self.clip = params, d, clip
        self.sizes = [p.numel() for p in params]
        self.buf = torch.empty(sum(self.sizes), dtype=torch.float32).pin_memory()

    def __call__(self, extra):
        """extra: a small float tensor (loss sums and counts) reduced together with the gradients"""
        off = 0
        for p, n in zip(self.params, self.sizes):
            self.buf[off:off + n].copy_(p.grad.view(-1), non_blocking=True)
            off += n
        torch.cuda.synchronize()
        flat = torch.cat([self.buf, extra.float()])
        self.d.all_reduce(flat)
        grads = flat[:off]
        grads /= self.d.world
        # One norm for all machines: summation order differs with thread count, so rank 0's value is shared.
        norm = self.d.gather(float(grads.double().pow(2).sum().sqrt()))[0]
        coef = min(1.0, self.clip / (norm + 1e-6))
        if coef < 1.0:
            grads *= coef
        off = 0
        for p, n in zip(self.params, self.sizes):
            p.grad.view(-1).copy_(flat[off:off + n], non_blocking=True)
            off += n
        return flat[off:], norm


class EMA:
    """exponential moving average of the trainable parameters, kept on the CPU"""

    def __init__(self, params, decay):
        self.params, self.decay = params, decay
        self.shadow = [p.detach().float().cpu().clone() for p in params]

    @torch.no_grad()
    def update(self):
        for s, p in zip(self.shadow, self.params):
            s.mul_(self.decay).add_(p.detach().float().cpu(), alpha=1 - self.decay)

    @torch.no_grad()
    def swap(self):
        """exchange the live parameters and the averages (call twice to restore)"""
        for i, p in enumerate(self.params):
            live = p.detach().float().cpu()
            p.copy_(self.shadow[i].to(p.device, p.dtype))
            self.shadow[i] = live


def seg_loss(logits, batch):
    """per-pixel cross-entropy at each label's native size -> (mean loss, per-sample losses)"""
    per = []
    for i, s in enumerate(batch):
        lab = s["label"].to(logits.device)
        per.append(F.cross_entropy(upsample_to(logits[i], lab.shape)[None], lab[None]))
    per = torch.stack(per)
    return per.mean(), per.detach()


@torch.no_grad()
def validate(model, valset, d, limit):
    """per dataset: mean CE loss and mean per-case Dice over the val split, cases dealt over the machines"""
    items = []
    for name, cs in sorted(valset.items.items()):
        items += [(name, c) for c in (cs[:limit] if limit else cs)]
    mine = items[d.rank::d.world]
    out = []
    for k in range(0, len(mine), 4):
        batch = [valset.get(n, c) for n, c in mine[k:k + 4]]
        logits = model(torch.stack([b["image"] for b in batch]), [b["name"] for b in batch])
        for i, b in enumerate(batch):
            lab = b["label"].to(logits.device)
            up = upsample_to(logits[i], lab.shape)
            loss = F.cross_entropy(up[None], lab[None]).item()
            dice = case_dice(up.argmax(0).cpu().numpy(), b["label"].numpy(), NUM_CLASSES)
            out.append((b["name"], loss, dice))
    rows = [r for part in d.gather(out) for r in part]
    res = {}
    for name in sorted(valset.items):
        rs = [r for r in rows if r[0] == name]
        res[name] = {"loss": float(np.mean([r[1] for r in rs])), "dice": float(np.nanmean([r[2] for r in rs]))}
    res["mean"] = {k: float(np.mean([res[n][k] for n in valset.items])) for k in ("loss", "dice")}
    return res


def plot_history(run_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def read(path):
        rows = list(csv.DictReader(open(path)))
        return {k: np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows]) for k in rows[0]}

    tr = read(os.path.join(run_dir, "train_log.csv"))
    hp = os.path.join(run_dir, "history.csv")
    va = read(hp) if os.path.exists(hp) else None
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    k = np.ones(20) / 20
    smooth = np.convolve(tr["loss"], k, mode="valid") if len(tr["loss"]) >= 20 else tr["loss"]
    ax[0].plot(tr["step"][len(tr["step"]) - len(smooth):], smooth, "--", color="0.4", label="train (20-step mean)")
    if va is not None:
        ax[0].plot(va["step"], va["mean_loss"], "-o", color="k", label="val mean")
        for name in [c[:-5] for c in va if c.endswith("_dice") and not c.startswith("mean")]:
            ax[1].plot(va["step"], 100 * va[f"{name}_dice"], "-o", label=name)
        ax[1].plot(va["step"], 100 * va["mean_dice"], "-o", color="k", lw=2, label="mean")
    ax[0].set(xlabel="step", ylabel="cross-entropy", title="loss")
    ax[1].set(xlabel="step", ylabel="Dice (%)", title="validation Dice (EMA weights)")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "history.png"), dpi=120)
    plt.close(fig)


def save(path, model, opt, ema, step, best):
    names = [n for n, _ in model.trainable()]
    tmp = path + ".tmp"
    torch.save({"step": step, "best": best, "names": names,
                "params": {n: p.detach().cpu() for n, p in model.trainable()},
                "ema": dict(zip(names, ema.shadow)), "opt": opt.state_dict()}, tmp)
    os.replace(tmp, path)


def save_ema(path, model, ema, step, val):
    names = [n for n, _ in model.trainable()]
    torch.save({"step": step, "val": val, "ema": dict(zip(names, ema.shadow))}, path)


def main():
    a = parse()
    d = Dist()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(a.seed)
    names = a.datasets.split(",")
    run_dir = os.path.join(RUNS, a.run)
    if d.rank == 0:
        os.makedirs(run_dir, exist_ok=True)
        json.dump({**vars(a), "world": d.world}, open(os.path.join(run_dir, "args.json"), "w"), indent=1)

    model = SegModel(a.weights, a.split_layer)
    params = [p for _, p in model.trainable()]
    n_lora = sum(p.numel() for n, p in model.trainable() if "lora" in n)
    print(f"[rank {d.rank}] trainable {sum(p.numel() for p in params) / 1e6:.1f}M (LoRA {n_lora / 1e6:.1f}M), "
          f"split at layer {a.split_layer}", flush=True)
    opt = torch.optim.AdamW(model.param_groups(a.lr, a.lr_head), weight_decay=a.weight_decay, betas=(0.9, 0.999))
    ema = EMA(params, a.ema)
    sync = GradSync(params, d, a.clip)
    start, best = 0, -1.0
    last_path = os.path.join(run_dir, "last.pt")
    if a.resume and d.gather(os.path.exists(last_path) if d.rank == 0 else None)[0]:
        ck = torch.load(last_path, map_location="cpu", weights_only=False) if d.rank == 0 else None
        start, best = _restore(model, opt, ema, ck, d)
        del ck
    else:
        _broadcast_params(params, d)

    trainset, valset = SegSet(names, "train"), SegSet(names, "val")
    sampler = BalancedSampler(trainset, seed=a.seed * 1000 + d.rank + start)
    accum = a.per_machine_batch // a.micro_batch
    idx = {n: i for i, n in enumerate(names)}
    log_f = None
    if d.rank == 0:
        new = not os.path.exists(os.path.join(run_dir, "train_log.csv")) or start == 0
        log_f = open(os.path.join(run_dir, "train_log.csv"), "w" if new else "a", newline="")
        log_w = csv.writer(log_f)
        if new:
            log_w.writerow(["step", "loss"] + [f"loss_{n}" for n in names] +
                           ["lr", "grad_norm", "s_compute", "s_sync", "s_step", "mem0_gb", "mem1_gb"])
    last_ckpt = time.time()
    model.train()
    for step in range(start, a.steps):
        t0 = time.time()
        scale = lr_scale(step, a.steps, a.warmup)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * scale
        opt.zero_grad(set_to_none=False)
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        stats = torch.zeros(2 * len(names))
        for _ in range(accum):
            batch = sampler.batch(a.micro_batch)
            logits = model(torch.stack([b["image"] for b in batch]), [b["name"] for b in batch])
            loss, per = seg_loss(logits, batch)
            (loss / accum).backward()
            for b, l in zip(batch, per.cpu()):
                stats[idx[b["name"]]] += l
                stats[len(names) + idx[b["name"]]] += 1
        t1 = time.time()
        stats, gnorm = sync(stats)
        t2 = time.time()
        opt.step()
        ema.update()
        t3 = time.time()
        if a.checksum:
            cs = sum(float(p.detach().double().sum()) for p in params)
            got = d.gather(cs)
            assert max(got) - min(got) == 0, f"parameters diverged across machines: {got}"
        if d.rank == 0:
            sums, counts = stats[:len(names)], stats[len(names):]
            per_ds = [float(s / c) if c else float("nan") for s, c in zip(sums, counts)]
            mem = [torch.cuda.max_memory_allocated(dv) / 2**30 for dv in (model.dev0, model.dev1)]
            log_w.writerow([step + 1, f"{float(sums.sum() / counts.sum()):.5f}"] + [f"{x:.5f}" for x in per_ds] +
                           [f"{opt.param_groups[0]['lr']:.3e}", f"{gnorm:.4f}", f"{t1 - t0:.2f}", f"{t2 - t1:.2f}",
                            f"{t3 - t0:.2f}", f"{mem[0]:.2f}", f"{mem[1]:.2f}"])
            log_f.flush()
            if step < 5 or (step + 1) % 10 == 0:
                print(f"step {step + 1}/{a.steps} loss {float(sums.sum() / counts.sum()):.4f} "
                      f"compute {t1 - t0:.1f}s sync {t2 - t1:.1f}s mem {mem[0]:.1f}/{mem[1]:.1f} GB", flush=True)
        if (step + 1) % a.val_every == 0 or step + 1 == a.steps:
            model.eval()
            ema.swap()
            res = validate(model, valset, d, a.val_limit)
            ema.swap()
            model.train()
            if d.rank == 0:
                _append_history(run_dir, step + 1, res, names)
                print(f"val step {step + 1}: " + ", ".join(f"{n} {100 * res[n]['dice']:.1f}" for n in names) +
                      f" | mean {100 * res['mean']['dice']:.1f}", flush=True)
                if res["mean"]["dice"] > best:
                    best = res["mean"]["dice"]
                    save_ema(os.path.join(run_dir, "best.pt"), model, ema, step + 1, res)
                plot_history(run_dir)
        stop_now = os.path.exists(os.path.join(run_dir, "STOP"))
        ckpt_due = d.gather(time.time() - last_ckpt > a.ckpt_minutes * 60 or step + 1 == a.steps or stop_now)[0]
        if ckpt_due:
            if d.rank == 0:
                save(last_path, model, opt, ema, step + 1, best)
            last_ckpt = time.time()
            if d.gather(stop_now)[0]:
                break
    if log_f:
        log_f.close()
    d.barrier()
    d.close()


def _broadcast_params(params, d):
    """start every machine from rank 0's parameters"""
    if d.world == 1:
        return
    for p in params:
        t = p.detach().float().cpu()
        d.broadcast(t)
        with torch.no_grad():
            p.copy_(t.to(p.device, p.dtype))


def _restore(model, opt, ema, ck, d):
    """rank 0's last.pt -> every machine (parameters, EMA, optimizer state); returns (step, best)"""
    meta = d.gather(None if d.rank else {"step": ck["step"], "best": ck["best"]})[0]
    names = [n for n, _ in model.trainable()]
    tensors = dict(model.trainable())
    for i, n in enumerate(names):
        t = ck["params"][n].float() if d.rank == 0 else torch.empty(tensors[n].shape)
        d.broadcast(t)
        with torch.no_grad():
            tensors[n].copy_(t.to(tensors[n].device, tensors[n].dtype))
        e = ck["ema"][n].float() if d.rank == 0 else torch.empty(tensors[n].shape)
        d.broadcast(e)
        ema.shadow[i] = e
    state = d.gather(None if d.rank else {"param_groups": ck["opt"]["param_groups"],
                                          "keys": sorted(ck["opt"]["state"])})[0]
    full = {"param_groups": state["param_groups"], "state": {}}
    p = opt.param_groups[0]["params"] + opt.param_groups[1]["params"]
    for k in state["keys"]:
        shape = p[k].shape
        entry = {}
        for field in ("exp_avg", "exp_avg_sq"):
            t = ck["opt"]["state"][k][field].float() if d.rank == 0 else torch.empty(shape)
            d.broadcast(t)
            entry[field] = t.to(p[k].device)
        entry["step"] = torch.tensor(float(meta["step"]))
        full["state"][k] = entry
    opt.load_state_dict(full)
    print(f"[rank {d.rank}] resumed at step {meta['step']}", flush=True)
    return meta["step"], meta["best"]


def _append_history(run_dir, step, res, names):
    path = os.path.join(run_dir, "history.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["step", "mean_loss", "mean_dice"] + [f"{n}_{k}" for n in names for k in ("loss", "dice")])
        w.writerow([step, f"{res['mean']['loss']:.5f}", f"{res['mean']['dice']:.5f}"] +
                   [f"{res[n][k]:.5f}" for n in names for k in ("loss", "dice")])


if __name__ == "__main__":
    main()
