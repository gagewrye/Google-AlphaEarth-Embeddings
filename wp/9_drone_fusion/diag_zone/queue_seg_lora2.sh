#!/bin/bash
# Round fourteen, second screen (2026-12-24, Gage: "try other lora and plain adding a channel as well"). Same task and settings as
# queue_seg_lora.sh (binary mangrove, site held out, SegFormer-B2, Jaccard loss, batch 8, lr 6e-5, 5 epochs; base and shuffle scored).
# usage: queue_seg_lora2.sh "<seeds>" "<variants>"   (defaults: seed 0, all variants)
#   early        the embedding upsampled to the image grid as 64 extra input channels; whole network training
#   early_frz    the same with the encoder frozen and plain rank-16 LoRA
#   block_frz    plain rank-16 LoRA, encoder frozen, and the old fusion block after the encoder
#   alora        encoder frozen; the embedding added in the low-rank space of every update (instead of scaling it)
#   clora_mean   encoder frozen; gated updates with one gate per tile (tile-mean embedding)
#   clora_r4, clora_r64   the gated updates of the first screen at rank 4 and rank 64
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}        # set PY to another interpreter if needed
B="--arch segformer --bce-weight 0 --batch 8 --lr 6e-5 --variants base,shuffle --arm drone_ae"
N="Round 14, second screen of ways to give SegFormer the AlphaEarth embedding: plain input channels, LoRA with the old block, additive and per-tile conditioning, rank 4 and 64. Reference: round-one SegFormer runs and the gated LoRA of the first screen."
L="--freeze --fusion-lr-mult 5"
for seed in ${1:-0}; do for v in ${2:-early early_frz block_frz alora clora_mean clora_r4 clora_r64}; do
  case $v in
    early)      A="--fusion early";;
    early_frz)  A="--fusion early --lora 16 $L";;
    block_frz)  A="--fusion bottleneck --lora 16 $L";;
    alora)      A="--fusion alora --lora 16 $L";;
    clora_mean) A="--fusion clora_mean --lora 16 $L";;
    clora_r4)   A="--fusion clora --lora 4 $L";;
    clora_r64)  A="--fusion clora --lora 64 $L";;
    *) echo "unknown variant $v" >> logs/seglora/train.log; continue;;
  esac
  for sp in loso_jamaica loso_la_paz loso_puerto_san_carlos; do
    $PY -m fusion.train $B $A --split $sp --seed $seed --note "$N" >> logs/seglora/train.log 2>&1
  done
done; done
echo "queue seg lora 2 done (seeds ${1:-0}; ${2:-all})" >> logs/seglora/train.log
