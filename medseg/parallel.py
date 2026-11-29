"""How the model and its gradients are spread over processes and GPUs.

fsdp (default): one process per GPU, as torchrun starts them, over NCCL. FSDP2 (torch.distributed.fsdp.fully_shard)
shards each decoder layer, the vision tower, the token embeddings and the remaining parameters over the GPUs of a shard
group, and replicates the shard groups (HSDP): gradients are reduce-scattered inside a group after every micro-batch and
all-reduced across groups once per optimizer step. The shard group is the GPUs of one machine by default (--shard-size,
LOCAL_WORLD_SIZE); --shard-size 1 keeps a whole copy on every GPU, which is plain data parallel for GPUs large enough to
hold the model.

split: one process per machine, the backbone's layers split over two GPUs (model.py), gradients averaged across machines
in one all_reduce of a CPU buffer over gloo or, with HUB_RANK set, through hub.py for networks where not every machine
can reach every other.

Both strategies expose the same few operations, so the training loop does not depend on which one runs: full() gathers a
parameter-shaped tensor whole, scatter() hands every process its part of a whole tensor held by rank 0, and wrap() turns
a local part back into the parameter's kind of tensor.
"""
import os
from datetime import timedelta

import torch
import torch.distributed as dist

from .model import SegModel, local_devices


class Comm:
    """collectives over all processes: torch.distributed (gloo or NCCL), or the hub when HUB_RANK is set"""

    def __init__(self, backend, device):
        self.rank = int(os.environ.get("RANK", 0))
        self.world = int(os.environ.get("WORLD_SIZE", 1))
        self.local_world = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
        self.device = torch.device(device)
        self.gpu_tensors = backend == "nccl"
        self.hub = None
        if self.world > 1 and "HUB_RANK" in os.environ:
            from .hub import HubComm
            self.hub = HubComm(self.rank, self.world, int(os.environ["HUB_RANK"]))
        elif self.world > 1:
            dist.init_process_group(backend, rank=self.rank, world_size=self.world, timeout=timedelta(minutes=30))

    def _collective(self, op, t):
        if self.gpu_tensors and t.device != self.device:
            x = t.to(self.device)
            op(x)
            t.copy_(x)
        else:
            op(t)
        return t

    def all_reduce(self, t):
        if self.hub:
            return self.hub.all_reduce(t)
        return self._collective(dist.all_reduce, t) if self.world > 1 else t

    def broadcast(self, t):
        if self.hub:
            return self.hub.broadcast(t)
        return self._collective(lambda x: dist.broadcast(x, 0), t) if self.world > 1 else t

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


def build(a):
    """-> (comm, strategy) for args a (--parallel, --split-layer, --shard-size, --cpu-offload)"""
    if a.parallel == "fsdp":
        dev = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"
        torch.cuda.set_device(dev)
        # gloo carries the collectives on tensors kept in CPU memory (--cpu-offload), NCCL those on the GPU
        comm = Comm("cpu:gloo,cuda:nccl", dev)
        return comm, FSDPStrategy(a, comm)
    dev0, dev1 = local_devices(2)
    torch.cuda.set_device(dev0)
    comm = Comm("gloo", "cpu")
    return comm, SplitStrategy(a, comm, dev0, dev1)


class SplitStrategy:
    def __init__(self, a, comm, dev0, dev1):
        self.comm = comm
        self.model = SegModel(a.weights, a.split_layer, dev0, dev1, skip16=a.skip16)
        self.params = [p for _, p in self.model.trainable()]
        self.sync = GradSync(self.params, comm, a.clip)

    def micro_batch(self, last):
        pass

    def reshard(self):
        pass

    def finish(self, stats):
        """gradients of this step averaged over processes and clipped -> (stats summed over processes, grad norm)"""
        return self.sync(stats)

    def local(self, t):
        return t

    def full(self, t):
        return t.detach()

    def scatter(self, whole, like):
        t = whole.float() if self.comm.rank == 0 else torch.empty(like.shape)
        return self.comm.broadcast(t).to(like.device, like.dtype)

    def wrap(self, local, like):
        return local


class FSDPStrategy:
    def __init__(self, a, comm):
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, OffloadPolicy, fully_shard

        self.comm = comm
        shard = a.shard_size or comm.local_world
        if comm.world % shard:
            raise ValueError(f"--shard-size {shard} does not divide the {comm.world} processes")
        if comm.world // shard == 1:
            mesh = init_device_mesh("cuda", (shard,), mesh_dim_names=("shard",))
        else:
            mesh = init_device_mesh("cuda", (comm.world // shard, shard), mesh_dim_names=("replicate", "shard"))
        model = SegModel(a.weights, None, comm.device, comm.device, place=False, skip16=a.skip16)
        kw = {"mesh": mesh, "mp_policy": MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
              "offload_policy": CPUOffloadPolicy() if a.cpu_offload else OffloadPolicy()}
        # Groups follow modules whose forward is called: SegModel runs the layers, the embeddings and the final norm
        # of the language model one by one rather than through the language model's own forward.
        for m in (*model.lm.layers, model.visual, model.lm.embed_tokens, model.lm.norm):
            shard_by_dtype(m, fully_shard, kw)
        shard_by_dtype(model, fully_shard, kw)
        self.model = model
        self.params = [p for _, p in model.trainable()]
        self.clip = a.clip
        print(f"[rank {comm.rank}] FSDP2 over mesh {tuple(mesh.shape)} {mesh.mesh_dim_names}", flush=True)

    def micro_batch(self, last):
        """across shard groups, gradients are all-reduced only after the last micro-batch of a step"""
        self.model.set_requires_all_reduce(last)

    def reshard(self):
        """back to sharded parameters after forward passes without backward (validation): FSDP keeps the outermost
        group gathered after its forward, expecting the backward that frees it"""
        from torch.distributed.fsdp import FSDPModule
        for m in self.model.modules():
            if isinstance(m, FSDPModule):
                m.reshard()

    def finish(self, stats):
        from torch.distributed.tensor import DTensor
        self.comm.all_reduce(stats)
        norm = torch.nn.utils.clip_grad_norm_(self.params, self.clip)
        return stats, float(norm.full_tensor() if isinstance(norm, DTensor) else norm)

    def local(self, t):
        return t.to_local()

    def full(self, t):
        return t.detach().full_tensor()

    def scatter(self, whole, like):
        from torch.distributed.tensor import distribute_tensor
        t = whole.to(self.comm.device, like.dtype) if self.comm.rank == 0 else \
            torch.empty(like.shape, dtype=like.dtype, device=self.comm.device)
        return distribute_tensor(t, like.device_mesh, like.placements, src_data_rank=0).to_local()

    def wrap(self, local, like):
        # zeros_like keeps the parameter's placement and device (CPU under --cpu-offload); DTensor.from_local would move
        # the part to the GPU of the mesh
        out = torch.zeros_like(like.detach())
        out.to_local().copy_(local)
        return out


def shard_by_dtype(module, fully_shard, kw):
    """fully_shard(module), first splitting off submodules until every FSDP group holds one parameter dtype, as FSDP2
    requires: a LoRA layer becomes a group for its frozen bf16 base weight and one for its float32 adapters"""
    from torch.distributed.fsdp import FSDPModule

    def unsharded(m):
        """parameters of m that no FSDP group holds yet"""
        if isinstance(m, FSDPModule):
            return []
        held = [n + "." for n, sub in m.named_modules() if n and isinstance(sub, FSDPModule)]
        return [p for n, p in m.named_parameters() if not any(n.startswith(h) for h in held)]

    if len({p.dtype for p in unsharded(module)}) > 1:
        for child in module.children():
            if unsharded(child):
                shard_by_dtype(child, fully_shard, kw)
    left = unsharded(module)
    if len({p.dtype for p in left}) > 1:
        raise ValueError(f"{type(module).__name__} holds parameters of several dtypes directly")
    if left:
        fully_shard(module, **kw)


class GradSync:
    """the trainable gradients flattened into one pinned CPU buffer, averaged over machines in one all_reduce"""

    def __init__(self, params, comm, clip):
        self.params, self.comm, self.clip = params, comm, clip
        self.sizes = [p.numel() for p in params]
        self.devices = sorted({p.device for p in params}, key=str)
        self.buf = torch.empty(sum(self.sizes), dtype=torch.float32).pin_memory()

    def __call__(self, extra):
        """extra: a small float tensor (loss sums and counts) reduced together with the gradients"""
        off = 0
        for p, n in zip(self.params, self.sizes):
            self.buf[off:off + n].copy_(p.grad.view(-1), non_blocking=True)
            off += n
        for dv in self.devices:
            torch.cuda.synchronize(dv)
        flat = torch.cat([self.buf, extra.float()])
        self.comm.all_reduce(flat)
        grads = flat[:off]
        grads /= self.comm.world
        # One norm for all machines: summation order differs with thread count, so rank 0's value is shared.
        norm = self.comm.gather(float(grads.double().pow(2).sum().sqrt()))[0]
        coef = min(1.0, self.clip / (norm + 1e-6))
        if coef < 1.0:
            grads *= coef
        off = 0
        for p, n in zip(self.params, self.sizes):
            p.grad.view(-1).copy_(flat[off:off + n], non_blocking=True)
            off += n
        return flat[off:], norm
