#!/usr/bin/env python3
"""
Headline chart for the README: one camera, before vs after the zero-copy fix.

Reads : results/4_zero_copy/zero_copy_summary.csv
Writes: charts/summary_before_after.png

Usage:
    python benchmarks/plot_summary.py
"""
import csv

import numpy as np

from plot_multi_stream import INK, INK2, MODELS, ROOT, SURFACE, plt

CSV = ROOT / "results" / "4_zero_copy" / "zero_copy_summary.csv"
OUT = ROOT / "charts" / "summary_before_after.png"

ARMS = [
    ("nvdec_old_ultra", "NVDEC lama (frame disalin ke CPU)", "#f47230"),
    ("cpu_ultra", "CPU decode (cara lama)", "#257de0"),
    ("nvdec_zc", "NVDEC zero-copy (baru)", "#00b894"),
]


def main():
    rows = list(csv.DictReader(open(CSV)))
    val = {(r["model"], r["arm"], k): float(r[k]) for r in rows for k in ("fps", "mean_cpu_percent")}

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    panels = [
        ("fps", "fps end-to-end, 1 kamera (lebih tinggi lebih baik)"),
        ("mean_cpu_percent", "CPU proses, % (100 = 1 core; lebih rendah lebih baik)"),
    ]
    x = np.arange(len(MODELS))
    width = 0.26
    for ax, (key, title) in zip(axes, panels):
        top = 0
        for i, (arm, label, color) in enumerate(ARMS):
            vals = [val[(m, arm, key)] for m in MODELS]
            top = max(top, *vals)
            bars = ax.bar(x + (i - 1) * width, vals, width, color=color, edgecolor=SURFACE, linewidth=2,
                          label=label)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom",
                        fontsize=8, color=INK)
        ax.set_ylim(0, top * 1.15)
        ax.set_xticks(x)
        ax.set_xticklabels(MODELS)
        ax.set_title(title, loc="left", fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.9), fontsize=9.5)
    fig.suptitle("Sebelum vs sesudah: frame NVDEC dibiarkan tetap di GPU", x=0.012, ha="left",
                 fontsize=13, color=INK)
    fig.text(0.012, 0.01, "Video DEV_Gerbang_Depan_2 (HEVC 1080p), TensorRT FP16, RTX 4050 Laptop.",
             fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.84))
    fig.savefig(OUT, dpi=140)
    print(OUT)


if __name__ == "__main__":
    main()
