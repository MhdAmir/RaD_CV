#!/usr/bin/env python3
"""
N videos at once (default 5) -> YOLO TensorRT: which frame path scales best?

Every arm runs one producer thread per video (decode [+ GPU preprocess]) and a
single consumer that runs inference, so all arms share the same threading shape
and only the frame path / batching changes.

Arms:
  cpu_ultra        cv2 decode (host) -> Ultralytics predict(), batch 1        [old way]
  nvdec_old_ultra  old NVDEC host-copy path -> predict(), batch 1             [old way]
  cpu_gpupre       cv2 decode -> upload -> GPU letterbox -> engine b1 -> GPU NMS
  nvdec_zc         NVDEC zero-copy -> GPU letterbox -> engine b1 -> GPU NMS
  cpu_gpupre_b5    as cpu_gpupre, one batch-5 engine call per round
  nvdec_zc_b5      as nvdec_zc,  one batch-5 engine call per round

Modes:
  throughput  producers decode as fast as they can; consumer takes one frame
              from every stream per round (fair round-robin). -> max capacity.
  realtime    each producer is paced to its video's native fps (like a live
              camera) and keeps only the newest frame (drop-old queue of 1).
              Consumer processes whatever is ready, never waits for a full batch
              (b5 arms pad empty slots). -> latency, drops, CPU at real load.

Usage:
    python benchmarks/multi_stream_benchmark.py
    python benchmarks/multi_stream_benchmark.py --models yolo11n --modes realtime --duration 10

Outputs:
    results/5_multi_camera/multi_stream_summary.csv
    charts/5_multi_camera/multi_stream_{throughput,realtime}.png
"""
import argparse
import csv
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
from cuda.bindings import driver

from decode_benchmark import FOOTAGE_DIR, GpuSampler, cpu_decode_frames, nvdec_decode_frames
from zero_copy_benchmark import IMGSZ, PERSON, CONF, IOU, letterbox_gpu, nvdec_device_frames

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "results" / "5_multi_camera"
CHART_DIR = ROOT / "charts" / "5_multi_camera"

DEFAULT_FILES = [
    "DEV_Gerbang_Depan_2.mp4",  # HEVC 1080p12, real camera
    "DEV_Gerbang_Depan_3.mp4",  # HEVC 1080p12, real camera
    "office.mp4",               # H.264 1080p25
    "road.mp4",                 # H.264 1080p25
    "people-walking_c.mp4",     # H.264 1080p25
]
DEFAULT_MODELS = ["yolo11n", "yolo11s", "yolo11m"]
ARMS = ["cpu_ultra", "nvdec_old_ultra", "cpu_gpupre", "nvdec_zc", "cpu_gpupre_b5", "nvdec_zc_b5"]
MODES = ["throughput", "realtime"]


# --------------------------------------------------------------------------- producers

class Producer(threading.Thread):
    """Decodes one video in its own thread and hands frames to the consumer.

    kind: "host_cpu" | "host_nvdec_old" -> item = host BGR numpy frame
          "gpu_cpu"  | "gpu_nvdec"      -> item = letterboxed (1,3,640,640) cuda tensor
    """

    def __init__(self, idx, path, kind, realtime, ctx, fps=None):
        super().__init__(daemon=True)
        self.idx, self.path, self.kind, self.realtime, self.ctx = idx, path, kind, realtime, ctx
        self.q = queue.Queue(maxsize=1 if realtime else 2)
        self.stop_ev = threading.Event()
        self.dropped = 0
        self.produced = 0
        cap = cv2.VideoCapture(str(path))
        self.src_fps = fps or cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()

    def _frames(self, stream):
        if self.kind == "host_cpu":
            return cpu_decode_frames(self.path)
        if self.kind == "host_nvdec_old":
            return nvdec_decode_frames(self.path)
        if self.kind == "gpu_cpu":
            return (torch.from_numpy(f).to("cuda").flip(-1) for f in cpu_decode_frames(self.path))
        if self.kind == "gpu_nvdec":
            return nvdec_device_frames(self.path, stream)
        raise ValueError(self.kind)

    def _put(self, item):
        if self.realtime:  # live camera: newest frame wins
            try:
                self.q.put_nowait(item)
            except queue.Full:
                try:
                    self.q.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass
                self.q.put_nowait(item)
            return True
        while not self.stop_ev.is_set():
            try:
                self.q.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def run(self):
        driver.cuCtxSetCurrent(self.ctx)
        torch.cuda.set_device(0)
        stream = torch.cuda.Stream()
        period = 1.0 / self.src_fps
        t_next = time.perf_counter()
        with torch.cuda.stream(stream):
            for f in self._frames(stream):
                if self.stop_ev.is_set():
                    return
                if self.kind.startswith("gpu"):
                    x, meta = letterbox_gpu(f)
                    ev = torch.cuda.Event()
                    ev.record(stream)
                    item = (x, meta, f.shape[:2], ev)
                else:
                    item = (f, None, f.shape[:2], None)
                if self.realtime:
                    t_next += period
                    delay = t_next - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                    else:
                        t_next = time.perf_counter()  # decoder fell behind: don't burst
                self.produced += 1
                if not self._put(item + (time.perf_counter(),)):
                    return


# --------------------------------------------------------------------------- inference

def nms_to_host(pred, metas, hws, nms_fn):
    """Batched GPU NMS, scale boxes back per frame, single small D2H copy per frame."""
    out = []
    for det, (gain, left, top), (h, w) in zip(nms_fn(pred, CONF, IOU, classes=[PERSON], max_det=300), metas, hws):
        det[:, [0, 2]] = ((det[:, [0, 2]] - left) / gain).clamp_(0, w)
        det[:, [1, 3]] = ((det[:, [1, 3]] - top) / gain).clamp_(0, h)
        out.append(det.cpu().numpy())
    return out


class Engine:
    def __init__(self, arm, model, nms_fn):
        from ultralytics import YOLO
        from ultralytics.nn.autobackend import AutoBackend

        self.arm, self.nms_fn = arm, nms_fn
        self.batch = 5 if arm.endswith("_b5") else 1
        suffix = "_b5" if self.batch == 5 else ""
        path = MODEL_DIR / f"{model}_fp16_{IMGSZ}{suffix}.engine"
        assert path.exists(), f"missing {path}"
        if arm.endswith("_ultra"):
            self.yolo = YOLO(str(path), task="detect")
            self.yolo.predict(np.zeros((1080, 1920, 3), np.uint8), device=0, imgsz=IMGSZ, verbose=False)
        else:
            self.backend = AutoBackend(str(path), device=torch.device("cuda:0"), verbose=False)
            self.backend(torch.zeros(self.batch, 3, IMGSZ, IMGSZ, device="cuda"))
            self.pad = torch.zeros(1, 3, IMGSZ, IMGSZ, device="cuda")

    def __call__(self, items):
        """items: list of (x, meta, hw, ev, t_ready). Returns list of n_person per item."""
        if self.arm.endswith("_ultra"):
            return [len(self.yolo.predict(x, device=0, imgsz=IMGSZ, classes=[PERSON], verbose=False)[0].boxes)
                    for x, *_ in items]
        cur = torch.cuda.current_stream()
        for _, _, _, ev, _ in items:
            cur.wait_event(ev)
        counts = []
        chunks = [items[i:i + self.batch] for i in range(0, len(items), self.batch)]
        for chunk in chunks:
            xs = [c[0] for c in chunk] + [self.pad] * (self.batch - len(chunk))
            pred = self.backend(torch.cat(xs) if self.batch > 1 else xs[0])
            pred = pred[0] if isinstance(pred, (list, tuple)) else pred
            dets = nms_to_host(pred[: len(chunk)], [c[1] for c in chunk], [c[2] for c in chunk], self.nms_fn)
            counts += [len(d) for d in dets]
        return counts


# --------------------------------------------------------------------------- one run

KIND = {
    "cpu_ultra": "host_cpu", "nvdec_old_ultra": "host_nvdec_old",
    "cpu_gpupre": "gpu_cpu", "cpu_gpupre_b5": "gpu_cpu",
    "nvdec_zc": "gpu_nvdec", "nvdec_zc_b5": "gpu_nvdec",
}


def run(arm, mode, model, paths, nms_fn, duration, warmup, ctx, fps=None):
    engine = Engine(arm, model, nms_fn)
    realtime = mode == "realtime"
    prods = [Producer(i, p, KIND[arm], realtime, ctx, fps) for i, p in enumerate(paths)]
    proc = psutil.Process()
    for p in prods:
        p.start()

    gpu = GpuSampler(interval=0.5)
    gpu.start()
    t0 = time.perf_counter()
    t_meas = None
    done = np.zeros(len(paths), int)
    lat_ms, cpu_samples, rss = [], [], []
    persons = 0
    drop0 = None
    last_tick = t0
    label = f"{mode}:{arm}+{model}"

    while True:
        now = time.perf_counter()
        if now - t0 >= warmup + duration:
            break
        if t_meas is None and now - t0 >= warmup:
            t_meas = now
            proc.cpu_percent(None)
            drop0 = [p.dropped for p in prods]
            prod0 = [p.produced for p in prods]

        if realtime:  # take whatever is ready, never wait for a full batch
            items = []
            for p in prods:
                try:
                    items.append((p.idx, p.q.get_nowait()))
                except queue.Empty:
                    pass
            if not items:
                time.sleep(0.0005)
                continue
        else:  # fair round-robin: one frame from every stream
            items = [(p.idx, p.q.get()) for p in prods]

        counts = engine([it for _, it in items])
        t_done = time.perf_counter()
        if t_meas is not None:
            for (idx, it), c in zip(items, counts):
                done[idx] += 1
                lat_ms.append((t_done - it[-1]) * 1000)
                persons += c
        if t_done - last_tick >= 1.0:
            last_tick = t_done
            if t_meas is not None:
                cpu_samples.append(proc.cpu_percent(None))
                rss.append(proc.memory_info().rss / 2**20)
            print(f"\r[{label:34s}] t={t_done - t0:5.1f}s total={done.sum():6d} "
                  f"cpu={cpu_samples[-1] if cpu_samples else 0:6.1f}%", end="", flush=True)

    el = time.perf_counter() - t_meas
    for p in prods:
        p.stop_ev.set()
    for p in prods:
        while p.is_alive():
            try:
                p.q.get_nowait()
            except queue.Empty:
                pass
            p.join(timeout=0.2)
    gpu.stop()
    torch.cuda.synchronize()
    print()

    s = [x for x in gpu.samples if x[0] >= warmup]
    per_stream = done / el
    produced = np.array([p.produced for p in prods]) - np.array(prod0)
    dropped = np.array([p.dropped for p in prods]) - np.array(drop0)
    lat = np.array(lat_ms) if lat_ms else np.array([0.0])
    return {
        "mode": mode, "arm": arm, "model": model, "streams": len(paths),
        "cam_fps": fps or "native",
        "total_fps": done.sum() / el,
        "min_stream_fps": per_stream.min(),
        "max_stream_fps": per_stream.max(),
        "drop_pct": 100.0 * dropped.sum() / max(produced.sum(), 1) if realtime else 0.0,
        "lat_p50_ms": float(np.percentile(lat, 50)),
        "lat_p95_ms": float(np.percentile(lat, 95)),
        "cpu_percent": float(np.mean(cpu_samples)) if cpu_samples else 0.0,
        "rss_mib": float(np.max(rss)) if rss else 0.0,
        "gpu_util": float(np.mean([x[1] for x in s])) if s else 0.0,
        "nvdec_util": float(np.mean([x[2] for x in s])) if s else 0.0,
        "vram_mib": float(np.max([x[4] for x in s])) if s else 0.0,
        "power_w": float(np.mean([x[3] for x in s])) if s else 0.0,
        "persons_per_frame": persons / max(done.sum(), 1),
    }


# --------------------------------------------------------------------------- charts

def plot(results, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(zip(ARMS, ["#9E9E9E", "#E45756", "#4C78A8", "#54A24B", "#72B7B2", "#2E7D32"]))
    panels = {
        "throughput": [("total_fps", "Total fps, 5 streams"), ("cpu_percent", "Process CPU % (100 = 1 core)")],
        "realtime": [("lat_p95_ms", "p95 latency (ms)"), ("cpu_percent", "Process CPU % (100 = 1 core)")],
    }
    for mode, metrics in panels.items():
        rs = [r for r in results if r["mode"] == mode]
        if not rs:
            continue
        models = [m for m in DEFAULT_MODELS if any(r["model"] == m for r in rs)]
        arms = [a for a in ARMS if any(r["arm"] == a for r in rs)]
        fig, axes = plt.subplots(1, len(metrics), figsize=(15, 5))
        for ax, (key, title) in zip(axes, metrics):
            width = 0.8 / len(arms)
            x = np.arange(len(models))
            for i, arm in enumerate(arms):
                vals = [next((r[key] for r in rs if r["model"] == m and r["arm"] == arm), 0) for m in models]
                bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=arm, color=colors[arm])
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
            ax.set_xticks(x)
            ax.set_xticklabels(models)
            ax.set_title(title)
        axes[0].legend(fontsize=8, ncol=2)
        fig.suptitle(f"5 concurrent videos -- {mode} mode (TensorRT FP16)")
        fig.tight_layout()
        fig.savefig(out_dir / f"multi_stream_{mode}.png", dpi=130)
        plt.close(fig)


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", nargs="+", default=DEFAULT_FILES)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    ap.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--warmup", type=float, default=5.0)
    ap.add_argument("--streams", type=int, default=None,
                    help="number of cameras; --files are reused round-robin (each copy decoded independently)")
    ap.add_argument("--fps", type=float, default=None, help="pace every camera at this fps in realtime mode")
    ap.add_argument("--out", default=str(OUT_DIR / "multi_stream_summary.csv"))
    ap.add_argument("--append", action="store_true", help="append to --out instead of overwriting")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    from ultralytics.utils.nms import non_max_suppression

    torch.cuda.set_device(0)
    torch.zeros(1, device="cuda")
    err, ctx = driver.cuCtxGetCurrent()
    files = args.files if args.streams is None else [args.files[i % len(args.files)] for i in range(args.streams)]
    paths = [FOOTAGE_DIR / f for f in files]
    for p in paths:
        assert p.exists(), p
    print(f"Device: {torch.cuda.get_device_name(0)} | {len(paths)} streams @ {args.fps or 'native'} fps: {', '.join(files)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for mode in args.modes:
        for model in args.models:
            for arm in args.arms:
                r = run(arm, mode, model, paths, non_max_suppression, args.duration, args.warmup, ctx, args.fps)
                results.append(r)
                print(f"  -> {r['total_fps']:6.1f} fps total (min/stream {r['min_stream_fps']:5.1f}) | "
                      f"lat p50/p95 {r['lat_p50_ms']:6.1f}/{r['lat_p95_ms']:6.1f} ms | drop {r['drop_pct']:4.1f}% | "
                      f"CPU {r['cpu_percent']:6.1f}% | RSS {r['rss_mib']:5.0f} MiB | GPU {r['gpu_util']:4.1f}% | "
                      f"NVDEC {r['nvdec_util']:4.1f}% | VRAM {r['vram_mib']:5.0f} MiB")

    out = Path(args.out)
    append = args.append and out.exists()
    with open(out, "a" if append else "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        if not append:
            w.writeheader()
        w.writerows(results)
    if not args.no_plot:
        plot(results, CHART_DIR)
    print(f"\nSummary: {out}\nCharts : {CHART_DIR}/multi_stream_*.png")


if __name__ == "__main__":
    main()
