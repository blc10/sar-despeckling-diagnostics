"""R4 (round 2): CFAR detection applied as post-processing to the despeckled outputs of one real SARLO-80 patch.

    python revision/rev17_detection_maps.py --package <folder holding SAR/> --patches <dir with real_0..4.npy>
           --sar2sar <sar2sar_real_sub.npz> --protocol <a161_sarlo_real/PROTOKOL.json>
           [--patch chunk_002_shard-00050_00028538_p00]

For the selected patch, every method of the real-data test is rerun with the settings of the sealed protocol (as in
rev11/rev16). The cell-averaging CFAR statistic of each estimate (pixel over the mean of the 5-11 pixel ring) is
thresholded at the quantile of its own background for a false-alarm probability of 1e-3, exactly as in rev16, and
the strong scatterers of the observation with at least 14 dB observed contrast (the pseudo-targets of rev16) are
marked as kept or lost. The script writes the intensity crops and detection maps to results/rev17_detection_maps.npz
and the per-method counts to results/rev17_detection_maps.json; results/figures/figure9.png is drawn by --plot.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
OUT = HERE / "results"
PFA_Q = 0.999
GUARD = 5
MIN_DB = 14.0
SHOW = [("identity", "Observation"), ("lee_classical_7x7", "Lee 7 $\\times$ 7"), ("mulog_bm3d", "MuLoG+BM3D"),
        ("merlin_s1tops_official", "MERLIN (S1 TOPS weights)"), ("sar2sar_official_sub2", "SAR2SAR ($\\times$2 subsampling)"),
        ("mean_filter_7x7", "Mean filter 7 $\\times$ 7")]


def compute(a) -> None:
    import rev11_real_methods as R
    from sardiag import revision as rv
    R.init(a.package, a.patches, a.sar2sar, a.protocol)
    G, M = R.G, R.G["M"]
    ids = [str(x) for x in G["s2s"]["ids"]]
    j = ids.index(a.patch)
    i = int(G["s2s"]["index"][j])
    z = R.patch(i)
    noisy = (np.abs(z) ** 2).astype(np.float32)
    item = {"z": z, "noisy": noisy, "clean": noisy, "os_az": G["os"][0], "os_rg": G["os"][1], "pid": a.patch}
    pairs = []
    for g in R.CPU_GROUPS:
        pairs += M.cpu_estimates(g, item)
    for c in ("direct", "sub2"):
        est = M.ctx()["s3"].match_mean(np.square(G["s2s"][f"{c}_amplitude"][j].astype(np.float64)), noisy.astype(np.float64))
        pairs.append((f"sar2sar_official_{c}", est, None))
    for g in R.GPU_GROUPS:
        pairs += G["gpu"].estimates(g, item, G["scales"])
    noisy64 = np.clip(noisy.astype(np.float64), 1e-8, None)
    sel = rv.strong_scatterers(noisy64)
    contrast = rv.target_contrast_db(noisy64, sel)
    targets = [(r, c) for (r, c), cdb in zip(sel, contrast) if cdb >= MIN_DB]
    keep_bg = np.ones(noisy.shape, bool)
    for r, c in sel:
        keep_bg[max(r - GUARD, 0):r + GUARD + 1, max(c - GUARD, 0):c + GUARD + 1] = False
    store, summary = {"targets": np.array(targets)}, {"patch": a.patch, "pfa": 1 - PFA_Q, "min_contrast_db": MIN_DB,
                                                       "pseudo_targets": len(targets), "methods": {}}
    for name, est, _ in pairs:
        est = np.clip(np.asarray(est, np.float64), 1e-8, None)
        stat = rv.cfar_statistic(est)
        thr = float(np.quantile(stat[keep_bg], PFA_Q))
        det = stat > thr
        kept = [bool(rv._peak3(stat, r, c) > thr) for r, c in targets]
        summary["methods"][name] = {"kept": int(sum(kept)), "of": len(targets), "threshold": thr,
                                    "detections_outside_targets": int((det & keep_bg).sum()), "pixels": int(keep_bg.sum())}
        if name in dict(SHOW):
            store[f"{name}|img"] = est.astype(np.float32)
            store[f"{name}|det"] = det
            store[f"{name}|kept"] = np.array(kept)
    np.savez_compressed(OUT / "rev17_detection_maps.npz", **store)
    (OUT / "rev17_detection_maps.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for n, v in summary["methods"].items():
        print(f"{n:<32} kept {v['kept']}/{v['of']}  background detections {v['detections_outside_targets']}")


def plot(a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = np.load(OUT / "rev17_detection_maps.npz")
    tg = d["targets"]
    ref = d["identity|img"]
    mu = float(ref.mean())
    fig, ax = plt.subplots(2, len(SHOW), figsize=(17.0, 6.4), constrained_layout=True)
    for k, (name, label) in enumerate(SHOW):
        img, det, kept = d[f"{name}|img"], d[f"{name}|det"], d[f"{name}|kept"]
        db = 10 * np.log10(np.clip(img, 1e-8, None) / mu)
        ax[0, k].imshow(db, cmap="gray", vmin=-15, vmax=15, interpolation="nearest")
        from scipy.ndimage import binary_dilation
        ax[1, k].imshow(binary_dilation(det, np.ones((3, 3), bool)), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        for row in (0, 1):
            for (r, c), ok in zip(tg, kept):
                ax[row, k].add_patch(plt.Circle((c, r), 9, fill=False, lw=1.4, color="#1a9850" if ok else "#d73027"))
            ax[row, k].set_xticks([]); ax[row, k].set_yticks([])
        ax[0, k].set_title(f"({chr(97 + k)}) {label}", fontsize=12)
        ax[1, k].set_title(f"({chr(97 + len(SHOW) + k)}) kept {int(kept.sum())}/{len(kept)}", fontsize=12)
    (OUT / "figures").mkdir(exist_ok=True)
    fig.savefig(OUT / "figures" / "figure9.png", dpi=200)
    print("figure written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("--package", "--patches", "--sar2sar", "--protocol"):
        ap.add_argument(x)
    ap.add_argument("--patch", default="chunk_002_shard-00050_00028538_p00")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    plot(a) if a.plot else compute(a)
