"""Jeveration's dense-prediction path, trainable, on one GPU or with the backbone's layers split over two.

    picture + instruction -> frozen vision tower -> prefix (prompts.build_prefix) + 18 x 24 spatial queries
    -> backbone layers 0..k-1 on dev0 -> layers k.. on dev1 -> seg head -> 2-class map [B, 2, 144, 192]

With dev0 == dev1 the whole model sits on one GPU (needs about 20 GB); a split fits two 12 GB cards.

skip16 adds the vision tower's features of the 16 px patches, before they are merged 2 x 2 into the 32 px visual
tokens, to the head. The head's first layer runs on each query as before; its 1024-dim output is shared by the four
16 px patches of the query's cell, each adds its own projected patch feature, a hidden layer (1024 -> 1024, SiLU) follows,
and the last layer decodes a window per 16 px patch, overlap-added on the 36 x 48 grid into the same 144 x 192 map.

Trained, as in Jeveration: the shared LoRA adapters, the spatial queries, dense_q_vis and the head. The backbone's own
weights and the vision tower stay frozen. Autograd follows the hidden state across the device boundary, so backward
needs nothing extra; each layer's LoRA weights, gradients and optimizer state live on that layer's GPU.
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from jeveration import config
from jeveration.backbone import load_backbone, load_text_tokenizer
from jeveration.dense import assemble
from jeveration.model import Jeveration
from jeveration.prompts import SourcePromptTokenizer, build_prefix, vision_tokens

from .tasks import NUM_CLASSES, TASKS

GENERATION_MODULES = ("z_in", "t_mlp", "h_mlp", "cond", "head", "code_head", "code_wide")


def local_devices(gpus_per_process):
    """(dev0, dev1) for a process that spreads the model over gpus_per_process (1 or 2) GPUs: process LOCAL_RANK on a
    machine takes the next gpus_per_process visible GPUs"""
    first = int(os.environ.get("LOCAL_RANK", 0)) * gpus_per_process
    if first + gpus_per_process > torch.cuda.device_count():
        raise RuntimeError(f"process {first // gpus_per_process} needs GPUs {first}..{first + gpus_per_process - 1}, "
                           f"but only {torch.cuda.device_count()} are visible")
    return f"cuda:{first}", f"cuda:{first + gpus_per_process - 1}"


def _move(x, dev):
    if isinstance(x, torch.Tensor):
        return x.to(dev, non_blocking=True)
    if isinstance(x, (tuple, list)):
        return type(x)(_move(t, dev) for t in x)
    return x


class SegModel(nn.Module):
    def __init__(self, weights, split_layer=None, dev0="cuda:0", dev1=None, backbone=None, grad_checkpoint=True,
                 place=True, skip16=False):
        """split_layer: first backbone layer on dev1 (ignored on one device); place=False leaves every parameter on the
        CPU, for a wrapper such as FSDP to place; skip16: the 16 px patch features reach the head (module docstring)"""
        super().__init__()
        self.dev0, self.dev1 = torch.device(dev0), torch.device(dev1 or dev0)
        lm, visual = load_backbone(backbone, torch.bfloat16)
        jev = Jeveration(lm, visual)
        jev.load_weights(weights)
        for name in GENERATION_MODULES:
            delattr(jev, name)
        del jev.z_pos, jev.mask_emb
        self.lm, self.visual = jev.lm, jev.visual
        self.dense_queries, self.dense_q_vis = jev.dense_queries, jev.dense_q_vis
        self.grid = jev.dense_grid
        self.n_q = jev.dense_n
        self.skip16 = skip16
        # output values per side of one cell: a 32 px query cell, or a 16 px patch with skip16
        self.sub = config.DENSE_SUB // 2 if skip16 else config.DENSE_SUB
        win = 2 * self.sub
        released = jev.dense_heads["seg"]
        self.head = nn.Sequential(nn.Linear(lm.config.hidden_size, config.DENSE_HEAD_WIDTH), nn.SiLU(),
                                  nn.Linear(config.DENSE_HEAD_WIDTH, win * win * NUM_CLASSES))
        if skip16:
            self.head_skip = nn.Linear(visual.config.hidden_size, config.DENSE_HEAD_WIDTH)
            self.head_mid = nn.Linear(config.DENSE_HEAD_WIDTH, config.DENSE_HEAD_WIDTH)
            self._patch_features = None
            # the merger's own LayerNorm output: the 16 px patch features exactly as the merger reads them, captured
            # inside the vision tower's forward, where FSDP holds its parameters gathered
            visual.merger.norm.register_forward_hook(lambda m, i, o: setattr(self, "_patch_features", o))
        with torch.no_grad():
            self.head[0].weight.copy_(released[0].weight)
            self.head[0].bias.copy_(released[0].bias)
        del jev

        self.n_layers = lm.config.num_hidden_layers
        self.layer_types = lm.config.layer_types
        self.split = self.n_layers if split_layer is None or self.dev0 == self.dev1 else split_layer
        self.grad_checkpoint = grad_checkpoint
        self.ptok = SourcePromptTokenizer(load_text_tokenizer(backbone))
        self.instr_ids = {n: self.ptok.encode(t.instruction, cut=False) for n, t in TASKS.items()}

        self.requires_grad_(False)
        for n, p in self.named_parameters():
            if n.endswith((".lora_A", ".lora_B")) or n.startswith(("dense_queries", "dense_q_vis", "head")):
                p.requires_grad_(True)
        if place:
            self._place()

    def _place(self):
        d0, d1 = self.dev0, self.dev1
        self.visual.to(d0)
        for name, child in self.lm.named_children():
            if name != "layers":
                child.to(d0)
        for i, layer in enumerate(self.lm.layers):
            layer.to(d0 if i < self.split else d1)
        self.lm.norm.to(d1)
        self.dense_queries.data = self.dense_queries.data.to(d0)
        self.dense_q_vis.to(d0)
        self.head.to(d1)
        if self.skip16:
            self.head_skip.to(d1)
            self.head_mid.to(d1)

    def trainable(self):
        return [(n, p) for n, p in self.named_parameters() if p.requires_grad]

    def param_groups(self, lr_backbone, lr_head):
        body = [p for n, p in self.trainable() if not n.startswith("head")]
        head = [p for n, p in self.trainable() if n.startswith("head")]
        return [{"params": body, "lr": lr_backbone, "base_lr": lr_backbone},
                {"params": head, "lr": lr_head, "base_lr": lr_head}]

    def _backbone(self, x, mask, rope_pos):
        """jeveration.backbone.backbone_forward over two devices, each layer recomputed in backward when checkpointing"""
        from transformers.masking_utils import create_causal_mask
        lm = self.lm
        b, n = x.shape[:2]
        pos = torch.arange(n, device=x.device).view(1, 1, -1).expand(4, b, -1)
        block = torch.full((b, n), -1, dtype=torch.long, device=x.device)
        block[:, n - self.n_q:] = 0
        full = create_causal_mask(config=lm.config, inputs_embeds=x, attention_mask=mask, past_key_values=None,
                                  position_ids=pos[0], block_sequence_ids=block)
        linear = lm._update_linear_attn_mask(mask, None)
        pe = lm.rotary_emb(x, rope_pos)
        pos0 = pos[0]
        h = x
        for i, layer in enumerate(lm.layers[:self.n_layers]):
            if i == self.split:
                h, full, linear, pe, pos0 = (_move(t, self.dev1) for t in (h, full, linear, pe, pos0))
            m = linear if self.layer_types[i] == "linear_attention" else full

            def run(h_, layer=layer, m=m, pe=pe, pos0=pos0):
                return layer(h_, position_embeddings=pe, attention_mask=m, position_ids=pos0, past_key_values=None,
                             use_cache=False)

            h = checkpoint(run, h, use_reentrant=False) if self.grad_checkpoint and torch.is_grad_enabled() else run(h)
        if self.split >= self.n_layers:
            h = h.to(self.dev1)
        return lm.norm(h)

    def forward(self, images, names):
        """images: uint8 [B, 576, 768, 3] (any device); names: the dataset of each row -> logits [B, 2, 144, 192] on dev1"""
        x = images.to(self.dev0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vis, grid = vision_tokens(self.visual, x)
            assert grid == self.grid, grid
            emb, mask, rope = build_prefix(self.lm, self.ptok, vis, grid, [self.instr_ids[n] for n in names])
            gh, gw = grid
            b = emb.shape[0]
            q = self.dense_queries.unsqueeze(0) + self.dense_q_vis(vis.float())
            xs = torch.cat([emb, q.to(emb.dtype)], 1)
            m = torch.cat([mask, mask.new_ones(b, self.n_q)], 1)
            row = torch.arange(gh, device=self.dev0).repeat_interleave(gw)
            col = torch.arange(gw, device=self.dev0).repeat(gh)
            t_ = (rope[:, :, -1].amax(0) + 1)[:, None].expand(-1, self.n_q)
            img_start = len(self.ptok.head_ids)
            cells = torch.stack([t_, (img_start + row).expand(b, -1), (img_start + col).expand(b, -1)])
            h = self._backbone(xs, m, torch.cat([rope, cells], 2))
            hq = h[:, -self.n_q:].float()
            if not self.skip16:
                return assemble(self.head(hq).float(), gh, gw, self.sub, NUM_CLASSES)
            z = self.head[1](self.head[0](hq)).view(b, gh, gw, 1, 1, -1)
            # the vision tower orders its 16 px patches by query cell, 2 x 2 per cell (prompts.patchify)
            f = self._patch_features.to(z.device).view(b, gh, gw, 2, 2, -1)
            self._patch_features = None
            u = (z + self.head_skip(f)).permute(0, 1, 3, 2, 4, 5).reshape(b, 4 * gh * gw, -1)
            o = self.head[2](F.silu(self.head_mid(u)))
        return assemble(o.float(), 2 * gh, 2 * gw, self.sub, NUM_CLASSES)


def upsample_to(logits, size):
    """logits [C, h, w] -> [C, H, W], bilinear as in JeverationPipeline.dense_predict"""
    return F.interpolate(logits[None].float(), size=size, mode="bilinear", align_corners=False)[0]
