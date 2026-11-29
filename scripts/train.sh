#!/bin/bash
# Starts this machine's processes of a training run with torchrun; the machine with NODE_RANK=0 also evaluates the best
# checkpoint on the test sets afterwards. Arguments go to medseg.train (--run is required).
#
#   one machine:      bash scripts/train.sh --run jev_med
#   ultrai, pooria, agah (12 GB cards):
#       NNODES=3 NODE_RANK=<0|1|2> MASTER_ADDR=192.168.2.1 IFNAME=<port> OFFLOAD=1 \
#           bash scripts/train.sh --run jev_med --micro-batch 8
#       IFNAME is eno1np0 on ultrai and pooria, eno2np1 on agah
#   80 GB GPUs:       NNODES=<n> NODE_RANK=<i> MASTER_ADDR=<node 0> SHARD_SIZE=1 bash scripts/train.sh --run jev_med
#
# NNODES, NODE_RANK, MASTER_ADDR, MASTER_PORT  torchrun's machines; rank 0 (logs, checkpoints) runs on NODE_RANK 0
# PARALLEL     fsdp: one process per GPU, FSDP2 (default); split: one process per machine over two GPUs, gloo
# SHARD_SIZE   fsdp: GPUs that share one copy of the model; default all GPUs of a machine, 1 a whole copy per GPU
# OFFLOAD=1    fsdp: keep parameters and optimizer state in CPU memory, so the model trains on 12 GB cards
# NPROC        processes on this machine; default one per visible GPU (fsdp) or 1 (split)
# IFNAME       network port to the other machines, for NCCL and gloo
# SPLIT        first backbone layer on the second GPU when the model is split (split, and the test evaluation)
# EVAL_GPUS    GPUs for the test evaluation (1 or 2, default 2)
# HUB_RANK ... route the gradients through medseg/hub.py, for machines that cannot all reach each other (implies
#              PARALLEL=split, started without torchrun): HUB_LISTEN / HUB_DIAL on the hub, LEAF_CONNECT / LEAF_LISTEN
#              on the others, RANK and WORLD_SIZE on all
set -eo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONWARNINGS=ignore::FutureWarning
[ -n "$IFNAME" ] && export NCCL_SOCKET_IFNAME=$IFNAME GLOO_SOCKET_IFNAME=$IFNAME
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29511}
SPLIT=${SPLIT:-16}
args=(--split-layer "$SPLIT" "$@")
[ -n "$SHARD_SIZE" ] && args+=(--shard-size "$SHARD_SIZE")
[ "$OFFLOAD" = 1 ] && args+=(--cpu-offload)

if [ -n "$HUB_RANK" ]; then
    .venv/bin/python -m medseg.train --parallel split "${args[@]}"
    NODE_RANK=${RANK:-0}
else
    PARALLEL=${PARALLEL:-fsdp}
    if [ -z "$NPROC" ]; then
        if [ "$PARALLEL" = fsdp ]; then
            NPROC=$(.venv/bin/python -c "import torch; print(torch.cuda.device_count())")
        else
            NPROC=1
        fi
    fi
    .venv/bin/torchrun --nnodes "$NNODES" --node-rank "$NODE_RANK" --nproc-per-node "$NPROC" \
        --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
        -m medseg.train --parallel "$PARALLEL" "${args[@]}"
fi

if [ "$NODE_RANK" = 0 ]; then
    run=$(python3 -c 'import sys; a=sys.argv; print(a[a.index("--run")+1])' "$@")
    .venv/bin/python -m medseg.evaluate --run "$run" --gpus "${EVAL_GPUS:-2}" --split-layer "$SPLIT"
fi
