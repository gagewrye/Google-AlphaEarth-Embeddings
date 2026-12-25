#!/bin/bash
# Round fourteen (2026-12-24, Gage: "maybe try a lora method"): AlphaEarth inside the SegFormer encoder instead of after it.
# usage: queue_seg_lora.sh "<seeds>"   (default "0": a one-seed screen)
# Binary mangrove task, site held out, SegFormer-B2, Jaccard loss, batch 8, lr 6e-5, 5 epochs: the settings of the round-one
# SegFormer runs (drone only 0.720 / 0.802 / 0.650; bottleneck after the encoder +0.016 / +0.014 / +0.035), which are the reference.
#   clora frz   low-rank updates (rank 16) on every encoder block, gated per token by the embedding; pretrained encoder frozen
#   lora frz    control: the same low-rank updates with no embedding (drone only), encoder frozen
#   clora       gated low-rank updates with the whole encoder training as before
# Low-rank updates and embedding projections train at 5x the learning rate (3e-4). Evaluation keeps base and shuffle.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}        # set PY to another interpreter if needed
B="--arch segformer --bce-weight 0 --batch 8 --lr 6e-5 --lora 16 --fusion-lr-mult 5 --variants base,shuffle"
N="Round 14, LoRA-style fusion test: AlphaEarth gates rank-16 updates inside every SegFormer encoder block (clora) instead of a block after the encoder; controls are plain LoRA without the embedding and the round-one SegFormer runs."
for seed in ${1:-0}; do for sp in loso_jamaica loso_la_paz loso_puerto_san_carlos; do
  $PY -m fusion.train $B --split $sp --seed $seed --arm drone_ae --fusion clora --freeze --note "$N" >> logs/seglora/train.log 2>&1
  $PY -m fusion.train $B --split $sp --seed $seed --arm drone --freeze --note "$N" >> logs/seglora/train.log 2>&1
  $PY -m fusion.train $B --split $sp --seed $seed --arm drone_ae --fusion clora --note "$N" >> logs/seglora/train.log 2>&1
done; done
echo "queue seg lora done (seeds ${1:-0})" >> logs/seglora/train.log
