#!/usr/bin/env python3
"""
Proof-of-concept: PyTorch (.pt, FP32) vs TensorRT FP16 (.engine) inference speed,
for open-source YOLO11 models, on this machine (RTX 4050 Laptop, driver 595.84,
CUDA 13.2, TensorRT 11.4 per RESEARCH.md section 12's compatibility matrix).

Exports each .pt model to a TensorRT FP16 engine via Ultralytics' built-in
exporter (model.export(format="engine", half=True)), then runs the same
decode -> detect loop as detect_benchmark.py with both backends, on the same
video, so the only variable is the inference backend.

Usage:
    python benchmarks/trt_benchmark.py                        # default: n/s/m, NVDEC decode
    python benchmarks/trt_benchmark.py --no-show
    python benchmarks/trt_benchmark.py --decode cpu nvdec --models yolo11n.pt

Outputs:
    results/3_tensorrt/trt_summary.csv
    charts/3_tensorrt/trt_fps_by_combo.png
    charts/3_tensorrt/trt_speedup.png
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from decode_benchmark import FOOTAGE_DIR, cpu_decode_frames, nvdec_decode_frames
from detect_benchmark import DEFAULT_FILES, run_combo

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "results" / "3_tensorrt"
CHART_DIR = ROOT / "charts" / "3_tensorrt"
DECODERS = {"cpu": cpu_decode_frames, "nvdec": nvdec_decode_frames}
DEFAULT_MODELS = ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"]


def export_engine(pt_name, imgsz=640):
    from ultralytics import YOLO

    engine_path = MODEL_DIR / pt_name.replace(".pt", f"_fp16_{imgsz}.engine")
    if engine_path.exists():
        print(f"  (reusing existing {engine_path.name})")
        return str(engine_path)

    print(f"  Exporting {pt_name} -> TensorRT FP16 engine (imgsz={imgsz}) ...")
    model = YOLO(str(MODEL_DIR / pt_name))
    out_path = Path(model.export(format="engine", half=True, imgsz=imgsz, device=0))
    if out_path != engine_path:
        out_path.rename(engine_path)
    return str(engine_path)


def plot_results(results, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [r["name"] for r in results]
    fps = [r["fps"] for r in results]

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(labels))
    colors = ["#4C78A8" if "pt" in r["backend"] else "#F58518" for r in results]
    ax.bar(x, fps, color=colors)
    for xi, v in zip(x, fps):
        ax.text(xi, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("End-to-end fps (decode + detect)")
    ax.set_title("PyTorch FP32 (blue) vs TensorRT FP16 (orange)")
    fig.tight_layout()
    fig.savefig(out_dir / "trt_fps_by_combo.png", dpi=130)
    plt.close(fig)

    # speedup per model size (same decode, pt vs engine)
    by_key = {}
    for r in results:
        key = (r["decode"], r["model_base"])
        by_key.setdefault(key, {})[r["backend"]] = r["fps"]
    labels2, speedups = [], []
    for (dec, model), d in sorted(by_key.items()):
        if "pt" in d and "engine" in d:
            labels2.append(f"{dec}+{model}")
            speedups.append(d["engine"] / d["pt"])
    if speedups:
        fig, ax = plt.subplots(figsize=(8, 5))
        x2 = np.arange(len(labels2))
        ax.bar(x2, speedups, color="#54A24B")
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
        for xi, v in zip(x2, speedups):
            ax.text(xi, v, f"{v:.2f}x", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x2)
        ax.set_xticklabels(labels2, rotation=20, ha="right")
        ax.set_ylabel("TensorRT FP16 speedup over PyTorch FP32 (x)")
        ax.set_title("TensorRT FP16 speedup, end-to-end pipeline")
        fig.tight_layout()
        fig.savefig(out_dir / "trt_speedup.png", dpi=130)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--files", nargs="+", default=DEFAULT_FILES)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--decode", nargs="+", default=["nvdec"], choices=list(DECODERS.keys()))
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--warmup", type=float, default=2.0)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    assert torch.cuda.is_available(), "CUDA not available -- TensorRT needs a GPU"
    print(f"Device: {torch.cuda.get_device_name(0)}")

    show = not args.no_show
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    for model_name in args.models:
        print(f"\n=== {model_name} ===")
        engine_path = export_engine(model_name)

        for backend_name, weights in [("pt", str(MODEL_DIR / model_name)), ("engine", engine_path)]:
            print(f"Loading backend={backend_name}: {weights}")
            model = YOLO(weights)

            for fname in args.files:
                path = FOOTAGE_DIR / fname
                if not path.exists():
                    print(f"SKIP {fname}: not found")
                    continue
                for dec_name in args.decode:
                    frame_iter = DECODERS[dec_name](path)
                    combo = f"{dec_name.upper()}+{model_name.replace('.pt','')}+{backend_name}"
                    print(f"\n--- {fname} | {combo} ---")
                    r = run_combo(
                        combo, frame_iter, model, 0, args.duration, args.warmup,
                        show, f"{fname} - {combo}",
                    )
                    r["file"] = fname
                    r["decode"] = dec_name
                    r["model_base"] = model_name.replace(".pt", "")
                    r["backend"] = backend_name
                    results.append(r)
                    print(f"  -> {r['fps']:6.1f} fps | {r['mean_infer_ms']:5.1f} ms/infer | "
                          f"{r['mean_cpu_percent']:6.1f}% CPU | {r['mean_gpu_util']:5.1f}% GPU")

    if show:
        cv2.destroyAllWindows()
    if not results:
        print("Nothing ran.")
        return

    summary_path = OUT_DIR / "trt_summary.csv"
    with open(summary_path, "w", newline="") as f:
        cols = ["file", "decode", "model_base", "backend", "fps", "mean_infer_ms",
                 "mean_cpu_percent", "mean_gpu_util", "mean_power_w"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in results:
            w.writerow({k: r[k] for k in cols})

    plot_results(results, CHART_DIR)
    print(f"\nSummary: {summary_path}")
    print(f"Charts : {CHART_DIR}/trt_*.png")


if __name__ == "__main__":
    main()
