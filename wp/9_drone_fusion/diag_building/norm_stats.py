"""AlphaEarth normalisation: does norm_stats change between within8 and within8_r8, and how far do the
test chunks' standardised embeddings move? Also how separable the sites are (Jamaica vs PSC mean)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from fusion.common import load_config
from fusion.data import AuxStore


def main():
    cfg = load_config(); data = Path(cfg["data_dir"])
    chunks = {c["name"]: c for c in json.loads((data / "chunks8.json").read_text())}
    test = cfg["splits8"]["within8"]["test"]
    tr = {s: json.loads(Path(f"results/{sub}/resnet18_8class_drone_{s}_s0.json").read_text())["train_chunks"]
          for s, sub in (("within8", "runs8"), ("within8_r8", "runs8_r8"))}
    allc = sorted(set(sum(tr.values(), [])) | set(test))
    st = AuxStore(data, [chunks[n] for n in allc], cfg["sites"], ["ae"], ["flight"])
    ns = {s: st.stats(v, "ae") for s, v in tr.items()}
    (m0, s0), (m1, s1) = ns["within8"], ns["within8_r8"]
    print("mean shift |dm|/s_old: median %.3f max %.3f ; sd ratio new/old median %.3f range %.3f-%.3f" %
          (np.median(np.abs(m1 - m0) / s0), np.max(np.abs(m1 - m0) / s0), np.median(s1 / s0), (s1 / s0).min(), (s1 / s0).max()))
    for c in test:
        x = st.rasters[(c, "ae", "flight")].reshape(64, -1)
        z0 = ((x - m0[:, None]) / s0[:, None]).mean(1); z1 = ((x - m1[:, None]) / s1[:, None]).mean(1)
        print(f"{c:14s} mean z (old norm) |.|={np.linalg.norm(z0):.2f}  (new norm) |.|={np.linalg.norm(z1):.2f}  "
              f"cos(z_old,z_new)={z0 @ z1 / np.linalg.norm(z0) / np.linalg.norm(z1):.3f}")


if __name__ == "__main__":
    main()
