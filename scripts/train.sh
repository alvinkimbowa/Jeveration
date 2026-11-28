#!/bin/bash
# One machine's rank of a data-parallel run; rank 0 also evaluates the best checkpoint on the test sets afterwards.
#   RANK=0 WORLD_SIZE=3 MASTER_ADDR=192.168.2.1 IFNAME=eno1np0 SPLIT=14 bash scripts/train.sh --run jev_med --steps 1700
set -eo pipefail
cd "$(dirname "$0")/.."
export MASTER_PORT=${MASTER_PORT:-29511}
export GLOO_SOCKET_IFNAME=${IFNAME:?network interface facing the other machines}
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
SPLIT=${SPLIT:-16}
.venv/bin/python -W ignore::FutureWarning -m medseg.train --split-layer "$SPLIT" "$@"
if [ "${RANK:-0}" = 0 ]; then
    run=$(python3 -c 'import sys; a=sys.argv; print(a[a.index("--run")+1])' "$@")
    .venv/bin/python -W ignore -m medseg.evaluate --run "$run" --split-layer "$SPLIT"
fi
