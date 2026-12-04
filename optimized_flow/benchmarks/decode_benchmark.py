#!/usr/bin/env python3
"""
Proof-of-concept benchmark: CPU decode vs NVDEC decode, on this exact machine
(RTX 4050 Laptop / AD107, i5-13450HX, driver 595.84).

What this validates (RESEARCH.md, section 1 and section 2):
  - "CPU decode wins on raw fps when cores are idle"
  - "NVDEC wins on fps-per-CPU-percent" (and takes ~0 host CPU, per the NVIDIA
    DeepStream table and the nelux README cited in RESEARCH.md)
  - The CPU-vs-NVDEC gap narrows at higher resolution (nelux: 4x at 1080p,
    narrower at 4K) -- tested here with a 1080p real-camera clip and a 4K clip.

CPU decode uses cv2.VideoCapture (OpenCV's bundled FFmpeg, software decode).
NVDEC decode uses PyNvVideoCodec with usedevicememory=False: every frame is copied to host RAM.
That is NOT zero-copy. It is fine for decode-only numbers, but detect_benchmark.py and
trt_benchmark.py reuse it, so their NVDEC results include a GPU -> CPU -> GPU round trip.
The real zero-copy path is in zero_copy_benchmark.py (see docs/KESIMPULAN.md section 2).

Usage:
    python benchmarks/decode_benchmark.py                      # default files, with imshow
    python benchmarks/decode_benchmark.py --no-show             # headless, cleaner numbers
    python benchmarks/decode_benchmark.py --duration 20 --files DEV_Gerbang_Depan_2.mp4

Outputs:
    results/1_decode/raw/decode_benchmark.csv      per-second (fps, cpu%, gpu%) samples
    results/1_decode/summary.csv                   one row per (file, engine)
    charts/1_decode/fps_vs_engine.png
    charts/1_decode/cpu_percent_vs_engine.png
    charts/1_decode/fps_per_cpu_percent.png
    charts/1_decode/timeseries_<file>.png
"""
import argparse
import csv
import os
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

import PyNvVideoCodec as nvc

FOOTAGE_DIR = Path("/home/amir/cctv-dev-temp")
ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "1_decode"
CHART_DIR = ROOT / "charts" / "1_decode"

DEFAULT_FILES = [
    "DEV_Gerbang_Depan_2.mp4",   # real deployed camera: 1920x1080, 12 fps, HEVC
    "office.mp4",                # generic 1080p clip
    "stairs_people.mp4",         # 4K H.264 stress case (narrows the CPU/NVDEC gap)
]

# DEV_Gerbang_Depan.mp4 and DEV_Tangga_Sayap_Kiri.mp4 have an mp4 edit-list that
# confuses PyNvVideoCodec's demuxer ("Codec not supported on this GPU" even
# though the stream itself is plain H.264 8-bit 4:2:0) -- a genuine finding,
# logged, but excluded from DEFAULT_FILES so the benchmark doesn't crash on it.


class GpuSampler:
    """Background nvidia-smi poller: gpu%, decoder%, power, VRAM."""

    def __init__(self, interval=1.0):
        self.interval = interval
        self.samples = []  # (t, gpu_util, dec_util, power_w, mem_used_mib)
        self._stop = threading.Event()
        self._t0 = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._t0 = time.time()
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)

    def _run(self):
        q = "utilization.gpu,utilization.decoder,power.draw,memory.used"
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                    timeout=2,
                ).decode().strip()
                gpu, dec, pw, mem = [x.strip() for x in out.split(",")]
                self.samples.append((time.time() - self._t0, float(gpu), float(dec), float(pw), float(mem)))
            except Exception:
                pass
            time.sleep(self.interval)


def cpu_decode_frames(path):
    """Software decode via OpenCV's bundled FFmpeg. Loops the file forever."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cv2 could not open {path}")
    while True:
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
            if not ok:
                cap.release()
                return
        yield frame  # BGR, host memory


def nvdec_decode_frames(path):
    """Hardware decode via PyNvVideoCodec (NVDEC). Loops the file forever."""
    path = str(path)
    while True:
        demuxer = nvc.CreateDemuxer(path)
        decoder = nvc.CreateDecoder(
            0, demuxer.GetNvCodecId(), 0, 0, False, 0, 0, nvc.OutputColorType.RGB
        )
        produced_any = False
        for pkt in demuxer:
            for fr in decoder.Decode(pkt):
                produced_any = True
                rgb = np.array(np.from_dlpack(fr), copy=True)  # own copy, host mem
                yield rgb[:, :, ::-1]  # view as BGR for cv2.imshow
        if not produced_any:
            return


def run_one(name, frame_iter, duration_s, warmup_s, show, window_name):
    proc = psutil.Process()
    proc.cpu_percent(None)  # prime the internal counter
    gpu = GpuSampler(interval=0.5)
    gpu.start()

    t_start = time.time()
    t_measure_start = None
    count = 0
    count_since_warmup = 0
    fps_series, cpu_series = [], []
    window_count, last_tick = 0, t_start

    for frame in frame_iter:
        now = time.time()
        count += 1
        if t_measure_start is None and (now - t_start) >= warmup_s:
            t_measure_start = now

        if t_measure_start is not None:
            count_since_warmup += 1
            window_count += 1

        if now - last_tick >= 1.0:
            inst_fps = window_count / (now - last_tick)
            cpu_pct = proc.cpu_percent(None)
            fps_series.append((now - t_start, inst_fps))
            cpu_series.append((now - t_start, cpu_pct))
            window_count, last_tick = 0, now
            print(
                f"\r[{name:7s}] t={now - t_start:5.1f}s  fps={inst_fps:7.1f}  "
                f"cpu={cpu_pct:6.1f}%  frames={count:6d}",
                end="",
                flush=True,
            )

        if show:
            disp = frame
            h, w = disp.shape[:2]
            if w > 1280:
                scale = 1280 / w
                disp = cv2.resize(disp, (int(w * scale), int(h * scale)))
            f_fps = fps_series[-1][1] if fps_series else 0.0
            f_cpu = cpu_series[-1][1] if cpu_series else 0.0
            cv2.putText(disp, f"{name}", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.putText(disp, f"FPS: {f_fps:6.1f}", (16, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.putText(disp, f"CPU: {f_cpu:5.1f}%", (16, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.imshow(window_name, disp)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if now - t_start >= duration_s:
            break

    print()
    gpu.stop()
    elapsed_measured = max(time.time() - (t_measure_start or t_start), 1e-6)
    overall_fps = count_since_warmup / elapsed_measured
    mean_cpu = float(np.mean([c for _, c in cpu_series])) if cpu_series else 0.0
    mean_gpu = float(np.mean([s[1] for s in gpu.samples])) if gpu.samples else 0.0
    mean_dec = float(np.mean([s[2] for s in gpu.samples])) if gpu.samples else 0.0
    mean_power = float(np.mean([s[3] for s in gpu.samples])) if gpu.samples else 0.0

    return {
        "name": name,
        "frames": count,
        "fps": overall_fps,
        "mean_cpu_percent": mean_cpu,
        "mean_gpu_util": mean_gpu,
        "mean_decoder_util": mean_dec,
        "mean_power_w": mean_power,
        "fps_per_cpu_percent": overall_fps / mean_cpu if mean_cpu > 0 else float("inf"),
        "fps_series": fps_series,
        "cpu_series": cpu_series,
    }


def plot_results(results, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = sorted(set(r["file"] for r in results))
    engines = ["CPU", "NVDEC"]
    colors = {"CPU": "#4C78A8", "NVDEC": "#F58518"}

    def get(file, engine):
        return next(r for r in results if r["file"] == file and r["engine"] == engine)

    # 1. FPS per file/engine
    x = np.arange(len(files))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, eng in enumerate(engines):
        vals = [get(f, eng)["fps"] for f in files]
        ax.bar(x + (i - 0.5) * w, vals, w, label=eng, color=colors[eng])
        for xi, v in zip(x + (i - 0.5) * w, vals):
            ax.text(xi, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(files, rotation=15, ha="right")
    ax.set_ylabel("Decode throughput (fps)")
    ax.set_title("CPU decode vs NVDEC -- raw throughput")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fps_vs_engine.png", dpi=130)
    plt.close(fig)

    # 2. CPU% per file/engine
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, eng in enumerate(engines):
        vals = [get(f, eng)["mean_cpu_percent"] for f in files]
        ax.bar(x + (i - 0.5) * w, vals, w, label=eng, color=colors[eng])
        for xi, v in zip(x + (i - 0.5) * w, vals):
            ax.text(xi, v, f"{v:.0f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(files, rotation=15, ha="right")
    ax.set_ylabel("Mean process CPU usage (%, can exceed 100% on multi-core)")
    ax.set_title("CPU decode vs NVDEC -- CPU cost")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "cpu_percent_vs_engine.png", dpi=130)
    plt.close(fig)

    # 3. Efficiency: fps per 1% CPU (log scale, this is the thesis)
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, eng in enumerate(engines):
        vals = [get(f, eng)["fps_per_cpu_percent"] for f in files]
        ax.bar(x + (i - 0.5) * w, vals, w, label=eng, color=colors[eng])
        for xi, v in zip(x + (i - 0.5) * w, vals):
            ax.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(files, rotation=15, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("fps per 1% CPU used (log scale)")
    ax.set_title("Efficiency: NVDEC frees the CPU, CPU-decode buys raw fps with cores")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fps_per_cpu_percent.png", dpi=130)
    plt.close(fig)

    # 4. Time series per file (fps + cpu over the run, both engines overlaid)
    for f in files:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        for eng in engines:
            r = get(f, eng)
            ts = r["fps_series"]
            if ts:
                ax1.plot([t for t, _ in ts], [v for _, v in ts], label=eng, color=colors[eng], marker="o", ms=3)
            cs = r["cpu_series"]
            if cs:
                ax2.plot([t for t, _ in cs], [v for _, v in cs], label=eng, color=colors[eng], marker="o", ms=3)
        ax1.set_ylabel("Instantaneous fps")
        ax1.set_title(f"{f} -- fps and CPU% over the run")
        ax1.legend()
        ax2.set_ylabel("Process CPU %")
        ax2.set_xlabel("seconds")
        ax2.legend()
        fig.tight_layout()
        safe = f.replace(".", "_")
        fig.savefig(out_dir / f"timeseries_{safe}.png", dpi=130)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--files", nargs="+", default=DEFAULT_FILES, help="filenames inside %s" % FOOTAGE_DIR)
    ap.add_argument("--duration", type=float, default=15.0, help="seconds measured per (file, engine)")
    ap.add_argument("--warmup", type=float, default=2.0, help="seconds discarded at the start of each run")
    ap.add_argument("--no-show", action="store_true", help="disable cv2.imshow (headless, cleaner numbers)")
    args = ap.parse_args()

    show = not args.no_show
    if show and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        print("No DISPLAY/WAYLAND_DISPLAY found -- forcing --no-show")
        show = False

    (OUT_DIR / "raw").mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    for fname in args.files:
        path = FOOTAGE_DIR / fname
        if not path.exists():
            print(f"SKIP {fname}: not found at {path}")
            continue

        print(f"\n=== {fname} ===")
        r_cpu = run_one("CPU", cpu_decode_frames(path), args.duration, args.warmup, show, f"{fname} - CPU decode")
        r_cpu["file"] = fname
        r_cpu["engine"] = "CPU"
        results.append(r_cpu)

        r_nv = run_one("NVDEC", nvdec_decode_frames(path), args.duration, args.warmup, show, f"{fname} - NVDEC decode")
        r_nv["file"] = fname
        r_nv["engine"] = "NVDEC"
        results.append(r_nv)

        print(
            f"  -> CPU:   {r_cpu['fps']:7.1f} fps  @ {r_cpu['mean_cpu_percent']:6.1f}% CPU\n"
            f"  -> NVDEC: {r_nv['fps']:7.1f} fps  @ {r_nv['mean_cpu_percent']:6.1f}% CPU, "
            f"{r_nv['mean_decoder_util']:5.1f}% decoder engine, {r_nv['mean_power_w']:5.1f} W"
        )

    if show:
        cv2.destroyAllWindows()

    if not results:
        print("No files could be benchmarked.")
        return

    # raw per-second samples
    raw_path = OUT_DIR / "raw" / "decode_benchmark.csv"
    with open(raw_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "engine", "t_s", "fps", "cpu_percent"])
        for r in results:
            cpu_by_t = dict(r["cpu_series"])
            for t, fps in r["fps_series"]:
                w.writerow([r["file"], r["engine"], f"{t:.2f}", f"{fps:.2f}", f"{cpu_by_t.get(t, ''):}"])

    # summary
    summary_path = OUT_DIR / "summary.csv"
    with open(summary_path, "w", newline="") as f:
        cols = ["file", "engine", "frames", "fps", "mean_cpu_percent", "mean_gpu_util",
                "mean_decoder_util", "mean_power_w", "fps_per_cpu_percent"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in results:
            w.writerow({k: r[k] for k in cols})

    plot_results(results, CHART_DIR)

    print(f"\nRaw samples : {raw_path}")
    print(f"Summary     : {summary_path}")
    print(f"Charts      : {CHART_DIR}/*.png")


if __name__ == "__main__":
    main()
