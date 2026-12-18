# Lead: is the fused SegFormer ignoring the embedding because its fusion block learns too slowly?

**Finding.** The SegFormer-B2 headline pair (Jaccard loss, lr 6e-5, batch 8) gained +0.016,
+0.014, +0.035 IoU from AlphaEarth with the site held out, against +0.059, +0.075, +0.196 for
the ResNet18 U-Net with the same fusion block. Shuffling the embedding at test time cost the
SegFormer 0.001, 0.005, 0.072 IoU (U-Net: 0.20, 0.20, 0.42): it hardly reads the input.

**Guess.** The new fusion block starts from random weights at a learning rate six tenths of the
U-Net runs' and sees half as many steps' worth of batches per image; it may simply be undertrained.

**Run.** The fused SegFormer again with the fusion block's learning rate at 10x (6e-4), all else
the same; 3 sites x 3 seeds, 1.4 GPU hours. `python -m fusion.queue headline_fuselr ...`

**Result: dead end. Closed 2026-12-18.** Gains +0.014 ± 0.017, +0.009 ± 0.014, +0.039 ± 0.037
(none clear); shuffled-input loss 0.001, 0.028, 0.087. The learning rate is not the reason.

**Not tested, most likely next.** In SegFormer the stride-32 stage is one of four inputs to an
all-MLP decode head, so a change there can be outvoted by the three finer stages; the U-Net
decoder starts from the stride-32 map, so everything downstream sees the injection. Injecting
after the decode head's fusion layer (or at every stage) is the test. Paper section affected:
the drone-fusion result should be stated for the U-Net, with SegFormer as an open item.

**Second attempt, 2026-12-18 (coordinator approved, capped at 3 GPU hours; used 1.3).** Injection
at every decode-head input (`--fusion multi`): gains +0.027 ± 0.010 (clear), +0.015 ± 0.013,
+0.005 ± 0.057; shuffled-input loss 0.002, 0.010, 0.058. Still not reading the embedding.
Stopped. Remaining untested ideas: a longer schedule or a frozen image path for the first
epochs, since the pretrained decode head may start from too good an image-only solution;
injection as tokens inside the encoder.
