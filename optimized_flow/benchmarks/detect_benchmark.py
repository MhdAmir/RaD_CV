#!/usr/bin/env python3
"""
Proof-of-concept: open-source YOLO detection speed, CPU decode vs NVDEC decode,
and model size (n/s/m) vs speed -- on this machine (RTX 4050 Laptop, i5-13450HX).

Builds on decode_benchmark.py (same decode generators). This adds a real
detection stage (Ultralytics YOLO11, open source, COCO-pretrained, class 0 =
person) on top of each decode path, so we can answer two questions with
actual measurements instead of guessing:

  1. Once detection is in the loop, does the decode path (CPU vs NVDEC)
     still matter, or does inference become the bottleneck?
  2. Which open-source YOLO size (n / s / m) is fastest on this GPU, and
     at what accuracy trade-off (per RESEARCH.md section 6 -- m-pose/m-det
     is the accuracy-heavy option, n is the safe real-time default)?

Usage:
    python benchmarks/detect_benchmark.py                       # default: 1 file, n/s/m, CPU+NVDEC decode
    python benchmarks/detect_benchmark.py --no-show              # headless, cleaner numbers
    python benchmarks/detect_benchmark.py --models yolo11n.pt yolo11s.pt
    python benchmarks/detect_benchmark.py --decode nvdec          # skip the CPU-decode arm

Outputs:
    results/2_detect/detect_summary.csv
    charts/2_detect/detect_fps_by_combo.png
    charts/2_detect/detect_infer_ms_by_combo.png
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

from decode_benchmark import (
    FOOTAGE_DIR,
    GpuSampler,
    cpu_decode_frames,
    nvdec_decode_frames,
)

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "results" / "2_detect"
CHART_DIR = ROOT / "charts" / "2_detect"

DEFAULT_FILES = ["DEV_Gerbang_Depan_2.mp4"]
DEFAULT_MODELS = ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"]
DECODERS = {"cpu": cpu_decode_frames, "nvdec": nvdec_decode_frames}

COCO_PERSON_CLASS = 0


def run_combo(name, frame_iter, model, device, duration_s, warmup_s, show, window_name):
    proc = psutil.Process()
    proc.cpu_percent(None)
    gpu = GpuSampler(interval=0.5)
    gpu.start()

    t_start = time.time()
    t_measure_start = None
    count, count_measured = 0, 0
    infer_ms_total = 0.0
    fps_series, cpu_series = [], []
    window_count, last_tick = 0, t_start

    for frame in frame_iter:
        now = time.time()
        count += 1
        if t_measure_start is None and (now - t_start) >= warmup_s:
            t_measure_start = now

        t0 = time.time()
        results = model.predict(
            frame, device=device, imgsz=640, classes=[COCO_PERSON_CLASS],
            verbose=False,
        )
        infer_ms = (time.time() - t0) * 1000.0
        r = results[0]

        if t_measure_start is not None:
            count_measured += 1
            window_count += 1
            infer_ms_total += infer_ms

        if now - last_tick >= 1.0:
            inst_fps = window_count / (now - last_tick)
            cpu_pct = proc.cpu_percent(None)
            fps_series.append((now - t_start, inst_fps))
            cpu_series.append((now - t_start, cpu_pct))
            window_count, last_tick = 0, now
            print(
                f"\r[{name:22s}] t={now - t_start:5.1f}s  fps={inst_fps:6.1f}  "
                f"cpu={cpu_pct:6.1f}%  persons={len(r.boxes):3d}  frames={count:6d}",
                end="",
                flush=True,
            )

        if show:
            disp = r.plot()
            h, w = disp.shape[:2]
            if w > 1280:
                scale = 1280 / w
                disp = cv2.resize(disp, (int(w * scale), int(h * scale)))
            f_fps = fps_series[-1][1] if fps_series else 0.0
            cv2.putText(disp, name, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.putText(disp, f"FPS: {f_fps:5.1f}", (16, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.imshow(window_name, disp)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if now - t_start >= duration_s:
            break

    print()
    gpu.stop()
    elapsed = max(time.time() - (t_measure_start or t_start), 1e-6)
    overall_fps = count_measured / elapsed
    mean_cpu = float(np.mean([c for _, c in cpu_series])) if cpu_series else 0.0
    mean_gpu = float(np.mean([s[1] for s in gpu.samples])) if gpu.samples else 0.0
    mean_power = float(np.mean([s[3] for s in gpu.samples])) if gpu.samples else 0.0
    mean_infer_ms = infer_ms_total / count_measured if count_measured else 0.0

    return {
        "name": name,
        "frames": count,
        "fps": overall_fps,
        "mean_cpu_percent": mean_cpu,
        "mean_gpu_util": mean_gpu,
        "mean_power_w": mean_power,
        "mean_infer_ms": mean_infer_ms,
        "fps_series": fps_series,
    }


def plot_results(results, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [r["name"] for r in results]
    fps = [r["fps"] for r in results]
    infer_ms = [r["mean_infer_ms"] for r in results]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(labels))
    bars = ax.bar(x, fps, color="#54A24B")
    for xi, v in zip(x, fps):
        ax.text(xi, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("End-to-end fps (decode + YOLO person detection)")
    ax.set_title("Decode path x model size -- full pipeline throughput")
    fig.tight_layout()
    fig.savefig(out_dir / "detect_fps_by_combo.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x, infer_ms, color="#E45756")
    for xi, v in zip(x, infer_ms):
        ax.text(xi, v, f"{v:.1f}ms", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Mean inference time per frame (ms)")
    ax.set_title("YOLO inference cost -- decode path x model size")
    fig.tight_layout()
    fig.savefig(out_dir / "detect_infer_ms_by_combo.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--files", nargs="+", default=DEFAULT_FILES)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--decode", nargs="+", default=list(DECODERS.keys()), choices=list(DECODERS.keys()))
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--warmup", type=float, default=2.0)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Inference device: {'cuda:0 (' + torch.cuda.get_device_name(0) + ')' if device == 0 else 'cpu'}")

    show = not args.no_show
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    for model_name in args.models:
        print(f"\nLoading {model_name} ...")
        model = YOLO(str(MODEL_DIR / model_name))

        for fname in args.files:
            path = FOOTAGE_DIR / fname
            if not path.exists():
                print(f"SKIP {fname}: not found")
                continue

            for dec_name in args.decode:
                frame_iter = DECODERS[dec_name](path)
                combo = f"{dec_name.upper()}+{model_name}"
                print(f"\n=== {fname} | {combo} ===")
                r = run_combo(
                    combo, frame_iter, model, device, args.duration, args.warmup,
                    show, f"{fname} - {combo}",
                )
                r["file"] = fname
                r["decode"] = dec_name
                r["model"] = model_name
                results.append(r)
                print(f"  -> {r['fps']:6.1f} fps  |  {r['mean_infer_ms']:5.1f} ms/infer  |  "
                      f"{r['mean_cpu_percent']:6.1f}% CPU  |  {r['mean_gpu_util']:5.1f}% GPU")

    if show:
        cv2.destroyAllWindows()

    if not results:
        print("Nothing ran.")
        return

    summary_path = OUT_DIR / "detect_summary.csv"
    with open(summary_path, "w", newline="") as f:
        cols = ["file", "decode", "model", "fps", "mean_infer_ms", "mean_cpu_percent", "mean_gpu_util", "mean_power_w"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in results:
            w.writerow({k: r[k] for k in cols})

    plot_results(results, CHART_DIR)

    print(f"\nSummary : {summary_path}")
    print(f"Charts  : {CHART_DIR}/detect_*.png")

    fastest = max(results, key=lambda r: r["fps"])
    print(f"\nFastest combo: {fastest['name']} on {fastest['file']} -> {fastest['fps']:.1f} fps")


if __name__ == "__main__":
    main()
