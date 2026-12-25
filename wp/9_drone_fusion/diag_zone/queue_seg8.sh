#!/bin/bash
# Round fourteen, 8-class part (2026-12-24): SegFormer-B2 on the round-thirteen recipe (within8_r8; zone189 0.15, agent_m42 0.30,
# drone03 0.15; guideline 4.2 agent labels), lr 6e-5, batch 8, 5 epochs. Reference: the fused ResNet18 of round thirteen.
# usage: queue_seg8.sh <arm> "<seeds>"
#   drone      SegFormer, drone image only, whole network training
#   clora      + AlphaEarth gating rank-16 low-rank updates in every encoder block (input dropout 0.3); extra flags in $EXTRA
#   clora_gsd  the same with the resolution (0.1 m drone crops, 0.3 m zone / agent / drone03 crops) as one more gate channel
#   early      + AlphaEarth upsampled to the image grid as 64 extra input channels (input dropout 0.3), whole network training
#   early_gsd  the same with the resolution as a 65th input channel
# EXTRA (environment): e.g. "--freeze" to keep the pretrained encoder weights fixed.
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-python}        # set PY to another interpreter if needed
B="--arch segformer --lr 6e-5 --batch 8 --split within8_r8 --ext zone189=0.15,agent_m42=0.3,drone03=0.15 --out-sub seg_r14/runs --wandb-group wp9_agent"
N="Round 14: SegFormer-B2 on the round-13 recipe (guideline 4.2 agent labels). Tests AlphaEarth inside the encoder (gated LoRA) and a resolution input against drone-only SegFormer and the fused ResNet18."
case $1 in
  drone)     A="--arm drone";;
  clora)     A="--arm drone_ae --fusion clora --lora 16 --fusion-lr-mult 5 --aux-dropout 0.3 $EXTRA";;
  clora_gsd) A="--arm drone_ae --fusion clora --lora 16 --fusion-lr-mult 5 --aux-dropout 0.3 --gsd $EXTRA";;
  early)     A="--arm drone_ae --fusion early --aux-dropout 0.3";;
  early_gsd) A="--arm drone_ae --fusion early --aux-dropout 0.3 --gsd";;
  *) echo "unknown arm $1"; exit 1;;
esac
for seed in ${2:-0 1 2}; do
  $PY -m fusion.train8 $B $A --seed $seed --note "$N" >> logs/seg8/train.log 2>&1
done
echo "queue seg8 $1 trained (seeds ${2:-0 1 2})" >> logs/seg8/train.log
