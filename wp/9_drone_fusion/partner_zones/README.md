# Partner zones (rounds eleven to fourteen)

Scripts that build the 0.3 m partner training caches, map whole zones with the trained models and compare maps with
and without the embedding. The partner imagery and labels are private. Nothing these scripts read or write is committed
except aggregate metric tables under `../results`.

Set `zones_dir` in `../config.local.yaml` to the folder that holds the partner data. The scripts expect this layout:

```
<zones_dir>/
  mosaics/Zone_<n>.tif                  0.3 m RGB mosaic of each zone
  pairs_v3/Zone_<n>/image.tif           the same mosaic, as an image / label pair folder
  ae/Zone_<n>_ae2024.tif                AlphaEarth 2024 embedding of the zone (fetch_ae.py writes it)
  qc_189/normalised/Zone_189/labels.tif hand 8-class relabel of Zone 189 (class + 1, 0 = no label)
  qc_189/pylon_mask.npy                 pixels of that relabel set to ignore
  eda/out/boxes.csv, chips.csv          the partner's mangrove boxes, in mosaic pixel coordinates
  agent_label/<run>/                    agent labelling output per zone: tile json files and
                                        tif/<zone>_agent_labels.tif, _agent_labels_mbox.tif, _agent_fine.tif
```

The agent labelling output comes from the agentic labelling pipeline, which is kept in its own repository.

| Script | What it does |
|---|---|
| `fetch_ae.py <year> <mosaic.tif> ...` | downloads the AlphaEarth annual embedding on the mosaic's 10 m UTM grid |
| `build_zone_train.py` | `data/zone189`: Zone 189 image, hand labels (two blocks held out) and embedding as arrays |
| `build_agent_train.py` | `data/agentz`: agent-labelled tiles of Zones 191-193 (training) and Zone 190 (test) |
| `build_agent_train_mbox.py` | `data/agentz_mbox`: the same with tree inside the partner mangrove boxes set to mangrove |
| `build_agent_train_v2.py` | `data/agentz_v2`: guideline version 4 codes |
| `build_agent_train_v42.py` | `data/agentz_v42`: the guideline 4.2 relabel used by rounds thirteen and fourteen; and `data/agentz_both`: Zone 190 test pixels where the guideline 3.3 consensus and the 4.2 labels agree |
| `build_agent_test_cons.py` | `data/agentz_cons`: Zone 190 test pixels confirmed by a second, blind labeller |
| `predict_ae.py` | 8-class map of a mosaic from one model or the mean of several (`--run`), with a confidence map |
| `run_seg14_zones.sh` | the delivered maps: mean of three fused SegFormer and three fused ResNet18 networks |
| `run_seg14_noae_zones.sh` | the image-only twin of the delivered maps |
| `add_class_table.py <dir>` | writes the class table into each `labels.tif` and `class_map.json` |
| `threat_indicators.py <dir> <out.csv>` | land cover within 30 m and 100 m of mangrove, per zone |
| `ae_examples.py table / render / zones` | scores held-out windows with and without the embedding and draws the comparisons |

Checks made on 2026-12-25 from this folder: `predict_ae.py` on a 2048 px window of Zone 190 gave the delivered map
on every pixel, and `ae_examples.py table` gave the same per-window table as the first run.
