#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-runs/safehair}
shift || true
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
CFG=${CFG:-configs/safehair.yaml}
AE_ITERS=${AE_ITERS:-60000}
FLOW_ITERS=${FLOW_ITERS:-120000}
JOINT_ITERS=${JOINT_ITERS:-30000}
JOINT_DINO_BLOCKS=${JOINT_DINO_BLOCKS:-4}
POLISH_ITERS=${POLISH_ITERS:-10000}
POLISH_CHAMFER=${POLISH_CHAMFER:-200}
RUN="torchrun --standalone --nproc_per_node $NGPU -m safe_hair.train --config $CFG"

if [ ! -f "$OUT/ae/last.pt" ] || ! python -c "import torch,sys; c=torch.load('$OUT/ae/last.pt',map_location='cpu',weights_only=False); sys.exit(c['step']<$AE_ITERS)"; then
  RES=$([ -f "$OUT/ae/last.pt" ] && echo "train.resume=$OUT/ae/last.pt" || true)
  $RUN train.stage=ae train.iters=$AE_ITERS train.warmup=2000 train.out_dir=$OUT/ae $RES "$@"
fi
if [ ! -f "$OUT/flow/last.pt" ] || ! python -c "import torch,sys; c=torch.load('$OUT/flow/last.pt',map_location='cpu',weights_only=False); sys.exit(c['step']<$FLOW_ITERS)"; then
  RES=$([ -f "$OUT/flow/last.pt" ] && echo "train.resume=$OUT/flow/last.pt" || true)
  $RUN train.stage=flow train.iters=$FLOW_ITERS train.ae_ckpt=$OUT/ae/last.pt train.out_dir=$OUT/flow $RES "$@"
fi
done_() { [ -f "$1/last.pt" ] && python -c "import torch,sys; c=torch.load('$1/last.pt',map_location='cpu',weights_only=False); sys.exit(c['step']<$2)"; }
if [ "$JOINT_ITERS" -gt 0 ] && ! done_ $OUT/joint $JOINT_ITERS; then
  RES=$([ -f "$OUT/joint/last.pt" ] && echo "train.resume=$OUT/joint/last.pt" || true)
  $RUN train.stage=joint train.iters=$JOINT_ITERS train.warmup=500 train.lr=1.0e-4 model.flow.dino_train_blocks=$JOINT_DINO_BLOCKS train.flow_ckpt=$OUT/flow/last.pt train.out_dir=$OUT/joint $RES "$@"
fi
if [ "$JOINT_ITERS" -gt 0 ] && [ "$POLISH_ITERS" -gt 0 ] && ! done_ $OUT/polish $POLISH_ITERS; then
  RES=$([ -f "$OUT/polish/last.pt" ] && echo "train.resume=$OUT/polish/last.pt" || true)
  $RUN train.stage=joint train.iters=$POLISH_ITERS train.warmup=300 train.lr=3.0e-5 loss.chamfer=$POLISH_CHAMFER model.flow.dino_train_blocks=$JOINT_DINO_BLOCKS train.flow_ckpt=$OUT/joint/last.pt train.out_dir=$OUT/polish $RES "$@"
fi
