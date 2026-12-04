#!/usr/bin/env python3
"""
Charts for the 8-camera test and the camera-count sweep.

Reads:
    results/5_multi_camera/multi_stream_8cam.csv    (8 cameras x 25 fps, from multi_stream_benchmark.py)
    results/5_multi_camera/multi_stream_sweep.csv   (10/12/16 cameras x 25 fps)
Writes:
    charts/5_multi_camera/multi_8cam_realtime.png   realtime: fps reached, drops, p95 latency, CPU
    charts/5_multi_camera/multi_8cam_throughput.png throughput: max fps and CPU
    charts/5_multi_camera/multi_camera_sweep.png    yolo11s / yolo11m from 8 to 16 cameras

Usage:
    python benchmarks/plot_multi_stream.py
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "5_multi_camera"
OUT = ROOT / "charts" / "5_multi_camera"

# Reference categorical palette, fixed order (validated: CVD + normal-vision pass;
# contrast WARN on slots 2-3 -> every mark carries a value label).
COLOR = {"cpu_ultra": "#257de0", "cpu_gpupre": "#f47230", "nvdec_zc": "#00b894"}
LABEL = {
    "cpu_ultra": "CPU decode + predict() (cara lama)",
    "cpu_gpupre": "CPU decode + preprocess GPU",
    "nvdec_zc": "NVDEC zero-copy",
}
ARMS = list(COLOR)
MODELS = ["yolo11n", "yolo11s", "yolo11m"]
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
})


def load(name):
    rows = []
    for r in csv.DictReader(open(RES / name)):
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
        rows.append(r)
    return rows


def grouped_bars(ax, rows, key, title, fmt="{:.0f}", ref=None, ref_label=None):
    width = 0.26
    x = np.arange(len(MODELS))
    top = 0
    for i, arm in enumerate(ARMS):
        vals = [next(r[key] for r in rows if r["model"] == m and r["arm"] == arm) for m in MODELS]
        top = max(top, *vals)
        # 2px surface gap between neighbouring bars via edgecolor
        bars = ax.bar(x + (i - 1) * width, vals, width, color=COLOR[arm], edgecolor=SURFACE, linewidth=2,
                      label=LABEL[arm])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom",
                    fontsize=8, color=INK)
    if ref is not None:
        ax.axhline(ref, color=INK2, linestyle=(0, (4, 3)), linewidth=1)
        top = max(top, ref)
        ax.text(-0.45, top * 1.12, f"- - -  {ref_label}", ha="left", va="center", fontsize=8.5, color=INK2)
    ax.set_ylim(0, top * 1.18 if top > 0 else 1)
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS)
    ax.set_title(title, loc="left", fontsize=11)


def chart_8cam(rows):
    rt = [r for r in rows if r["mode"] == "realtime"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    grouped_bars(axes[0, 0], rt, "total_fps", "fps tercapai (lebih tinggi lebih baik)", ref=200,
                 ref_label="target 8 x 25 = 200 fps")
    grouped_bars(axes[0, 1], rt, "drop_pct", "Frame terbuang, % (lebih rendah lebih baik)", fmt="{:.1f}")
    grouped_bars(axes[1, 0], rt, "lat_p95_ms", "Latency p95, ms (lebih rendah lebih baik)")
    grouped_bars(axes[1, 1], rt, "cpu_percent", "CPU proses, % (100 = 1 core; lebih rendah lebih baik)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.945), fontsize=9.5)
    fig.suptitle("8 kamera x 25 fps, mode realtime -- RTX 4050 Laptop, TensorRT FP16",
                 x=0.012, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(OUT / "multi_8cam_realtime.png", dpi=140)
    plt.close(fig)

    tp = [r for r in rows if r["mode"] == "throughput"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    grouped_bars(axes[0], tp, "total_fps", "fps maksimum, 8 kamera digabung (lebih tinggi lebih baik)")
    grouped_bars(axes[1], tp, "cpu_percent", "CPU proses, % (100 = 1 core; lebih rendah lebih baik)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.9), fontsize=9.5)
    fig.suptitle("8 kamera, mode throughput (decode secepat mungkin)", x=0.012, ha="left",
                 fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(OUT / "multi_8cam_throughput.png", dpi=140)
    plt.close(fig)


def chart_sweep(rows8, sweep):
    arms = ["cpu_gpupre", "nvdec_zc"]
    models = ["yolo11s", "yolo11m"]
    pts = [r for r in rows8 if r["mode"] == "realtime" and r["arm"] in arms and r["model"] in models] + sweep
    metrics = [
        ("total_fps", "fps tercapai"),
        ("drop_pct", "Frame terbuang, %"),
        ("gpu_util", "Pemakaian GPU, %"),
    ]
    fig, axes = plt.subplots(len(metrics), len(models), figsize=(13, 11))
    for c, model in enumerate(models):
        cams_all = sorted({int(r["streams"]) for r in pts if r["model"] == model})
        for rr, (key, ylabel) in enumerate(metrics):
            ax = axes[rr, c]
            ymax = 0
            if key == "total_fps":
                tgt = [n * 25 for n in cams_all]
                ax.plot(cams_all, tgt, color=INK2, linestyle=(0, (4, 3)), linewidth=1,
                        label="target = kamera x 25 fps")
                ymax = max(tgt)
            val = {(r["arm"], int(r["streams"])): r[key] for r in pts if r["model"] == model}
            for arm in arms:
                other = [a for a in arms if a != arm][0]
                rs = sorted((r for r in pts if r["model"] == model and r["arm"] == arm),
                            key=lambda r: r["streams"])
                xs = [int(r["streams"]) for r in rs]
                ys = [r[key] for r in rs]
                ymax = max(ymax, *ys)
                ax.plot(xs, ys, color=COLOR[arm], linewidth=2, label=LABEL[arm], zorder=3)
                ax.scatter(xs, ys, s=64, color=COLOR[arm], edgecolor=SURFACE, linewidth=2, zorder=4)
                # the higher of the two points at each x gets its label above, the lower below
                for xv, yv in zip(xs, ys):
                    ov = val.get((other, xv))
                    above = ov is None or yv > ov or (yv == ov and arm == "nvdec_zc")
                    dy, va = (9, "bottom") if above else (-11, "top")
                    ax.annotate(f"{yv:.0f}", (xv, yv), textcoords="offset points", xytext=(0, dy),
                                ha="center", va=va, fontsize=8, color=INK)
            ax.set_ylim(-ymax * 0.16, ymax * 1.2 if ymax else 1)
            if key in ("drop_pct", "gpu_util"):
                ax.set_ylim(-18, 112)
            ax.set_xticks(cams_all)
            ax.set_xlim(cams_all[0] - 0.8, cams_all[-1] + 0.8)
            if c == 0:
                ax.set_ylabel(ylabel)
            if rr == 0:
                ax.set_title(f"{model}", loc="left", fontsize=12)
            if rr == len(metrics) - 1:
                ax.set_xlabel("Jumlah kamera (masing-masing 25 fps)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.955), fontsize=9.5)
    fig.suptitle("Menambah kamera sampai pipeline jebol -- mode realtime",
                 x=0.012, ha="left", fontsize=13, color=INK)
    fig.text(0.012, 0.005,
             "Saat frame mulai terbuang, GPU baru terpakai 59-75%: batasnya proses Python (GIL), bukan GPU.",
             fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.925))
    fig.savefig(OUT / "multi_camera_sweep.png", dpi=140)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    rows8 = load("multi_stream_8cam.csv")
    sweep = load("multi_stream_sweep.csv")
    chart_8cam(rows8)
    chart_sweep(rows8, sweep)
    for n in ["multi_8cam_realtime.png", "multi_8cam_throughput.png", "multi_camera_sweep.png"]:
        print(OUT / n)


if __name__ == "__main__":
    main()
