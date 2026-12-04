#!/usr/bin/env python3
"""
End-to-end decode -> YOLO TensorRT benchmark: does NVDEC win once the frame
never leaves the GPU?

Why this exists: trt_benchmark.py showed NVDEC+engine at ~67 fps vs CPU+engine
at ~193 fps. That NVDEC path was not zero-copy:
  * decode_benchmark.nvdec_decode_frames() creates the decoder with
    usedevicememory=False, so PyNvVideoCodec already lands the frame in host RAM,
  * then np.array(..., copy=True) copies it again, [:, :, ::-1] makes it
    non-contiguous, Ultralytics letterboxes on the CPU and uploads it back,
  * decode and inference run serially in one Python thread.

Arms (same TensorRT engine for all, so only the frame path changes):
  cpu_ultra        cv2 decode (host)  -> model.predict()                      [old "cpu"]
  nvdec_old_ultra  old NVDEC host-copy path -> model.predict()                [old "nvdec"]
  cpu_gpupre       cv2 decode (host)  -> upload -> GPU letterbox -> engine -> GPU NMS
  nvdec_zc         NVDEC (device mem, torch's context+stream) -> GPU letterbox
                   -> engine -> GPU NMS. Only the final boxes go to the host.
  cpu_gpupre_thr   like cpu_gpupre, decode+preprocess in a producer thread
  nvdec_zc_thr     like nvdec_zc, decode+preprocess in a producer thread on its
                   own CUDA stream (pipelined with inference)

Usage:
    python benchmarks/zero_copy_benchmark.py
    python benchmarks/zero_copy_benchmark.py --models yolo11n --arms nvdec_zc cpu_gpupre --duration 10

Outputs:
    results/4_zero_copy/zero_copy_summary.csv
    charts/4_zero_copy/zero_copy_fps.png
    charts/4_zero_copy/zero_copy_cpu.png
"""
import argparse
import csv
import queue
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as F

import PyNvVideoCodec as nvc
from cuda.bindings import driver

from decode_benchmark import FOOTAGE_DIR, GpuSampler, cpu_decode_frames, nvdec_decode_frames

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "results" / "4_zero_copy"
CHART_DIR = ROOT / "charts" / "4_zero_copy"

DEFAULT_FILES = ["DEV_Gerbang_Depan_2.mp4"]
DEFAULT_MODELS = ["yolo11n", "yolo11s", "yolo11m"]
ARMS = ["cpu_ultra", "nvdec_old_ultra", "cpu_gpupre", "nvdec_zc", "cpu_gpupre_thr", "nvdec_zc_thr"]
IMGSZ = 640
PERSON = 0
CONF, IOU = 0.25, 0.7  # Ultralytics predict() defaults
_SENTINEL = object()


# --------------------------------------------------------------------------- decode

def nvdec_device_frames(path, stream):
    """NVDEC decode, output stays in device memory as a (H, W, 3) uint8 cuda tensor.

    The decoder shares torch's primary CUDA context and decodes on `stream`.
    The yielded tensor aliases a decoder surface: consume it (or clone it)
    before asking for the next frame.
    """
    err, ctx = driver.cuCtxGetCurrent()
    assert err == driver.CUresult.CUDA_SUCCESS and int(ctx) != 0, "torch CUDA context not current"
    path = str(path)
    while True:
        demuxer = nvc.CreateDemuxer(path)
        decoder = nvc.CreateDecoder(
            gpuid=0,
            codec=demuxer.GetNvCodecId(),
            cudacontext=int(ctx),
            cudastream=stream.cuda_stream,
            usedevicememory=True,
            outputColorType=nvc.OutputColorType.RGB,
        )
        produced = False
        for pkt in demuxer:
            for fr in decoder.Decode(pkt):
                produced = True
                yield torch.from_dlpack(fr)
        if not produced:
            return


def cpu_device_frames(path):
    """cv2 decode on the host, then upload to the GPU as (H, W, 3) uint8 RGB."""
    for bgr in cpu_decode_frames(path):
        t = torch.from_numpy(bgr).to("cuda", non_blocking=False)
        yield t.flip(-1)  # BGR -> RGB on the GPU


# --------------------------------------------------------------------------- GPU pre/post

def letterbox_gpu(rgb_hwc):
    """(H, W, 3) uint8 cuda -> (1, 3, 640, 640) float32 in [0, 1], plus (gain, padw, padh)."""
    h, w = rgb_hwc.shape[:2]
    gain = min(IMGSZ / h, IMGSZ / w)
    nh, nw = round(h * gain), round(w * gain)
    x = rgb_hwc.permute(2, 0, 1).unsqueeze(0).float()
    x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
    padh, padw = (IMGSZ - nh) / 2, (IMGSZ - nw) / 2
    top, left = round(padh - 0.1), round(padw - 0.1)
    out = torch.full((1, 3, IMGSZ, IMGSZ), 114.0, device=x.device)
    out[:, :, top:top + nh, left:left + nw] = x
    return out.div_(255.0), (gain, left, top)


def postprocess_gpu(pred, meta, orig_hw, nms_fn):
    """NMS on the GPU, scale boxes back to the original frame, then one small D2H copy."""
    det = nms_fn(pred, CONF, IOU, classes=[PERSON], max_det=300)[0]
    gain, left, top = meta
    det[:, [0, 2]] = ((det[:, [0, 2]] - left) / gain).clamp_(0, orig_hw[1])
    det[:, [1, 3]] = ((det[:, [1, 3]] - top) / gain).clamp_(0, orig_hw[0])
    return det.cpu().numpy()  # (n, 6): x1 y1 x2 y2 conf cls -- what a tracker would consume


# --------------------------------------------------------------------------- producers

def sync_gpu_items(dev_frames):
    """Serial: decode then preprocess on the current stream, in the caller's thread."""
    for f in dev_frames:
        x, meta = letterbox_gpu(f)
        yield x, meta, f.shape[:2], None


def threaded_gpu_items(make_dev_frames, stream, qsize=4):
    """Decode + preprocess in a producer thread on `stream`; hand over with a CUDA event."""
    q = queue.Queue(maxsize=qsize)
    stop = threading.Event()

    def worker():
        torch.cuda.set_device(0)
        try:
            with torch.cuda.stream(stream):
                for f in make_dev_frames():
                    x, meta = letterbox_gpu(f)  # x is a fresh tensor, so the surface can be reused
                    ev = torch.cuda.Event()
                    ev.record(stream)
                    while not stop.is_set():
                        try:
                            q.put((x, meta, f.shape[:2], ev), timeout=0.1)
                            break
                        except queue.Full:
                            pass
                    if stop.is_set():
                        return
        finally:
            q.put(_SENTINEL)

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    try:
        while True:
            item = q.get()
            if item is _SENTINEL:
                return
            yield item
    finally:
        stop.set()
        th.join(timeout=5)


# --------------------------------------------------------------------------- run loops

class Meter:
    def __init__(self, name, warmup_s):
        self.name, self.warmup_s = name, warmup_s
        self.proc = psutil.Process()
        self.proc.cpu_percent(None)
        self.gpu = GpuSampler(interval=0.5)
        self.gpu.start()
        self.t_start = time.time()
        self.t_measure = None
        self.n = 0
        self.infer_ms = 0.0
        self.persons = 0
        self.cpu = []
        self.win, self.last = 0, self.t_start

    def tick(self, infer_ms, n_persons):
        now = time.time()
        if self.t_measure is None and now - self.t_start >= self.warmup_s:
            self.t_measure = now
            self.proc.cpu_percent(None)
        if self.t_measure is not None:
            self.n += 1
            self.win += 1
            self.infer_ms += infer_ms
            self.persons += n_persons
        if now - self.last >= 1.0:
            fps = self.win / (now - self.last)
            if self.t_measure is not None:
                self.cpu.append(self.proc.cpu_percent(None))
            self.win, self.last = 0, now
            print(f"\r[{self.name:24s}] t={now - self.t_start:5.1f}s fps={fps:6.1f} "
                  f"cpu={self.cpu[-1] if self.cpu else 0:6.1f}%", end="", flush=True)
        return now - self.t_start

    def finish(self):
        print()
        self.gpu.stop()
        el = max(time.time() - (self.t_measure or self.t_start), 1e-6)
        s = [x for x in self.gpu.samples if x[0] >= self.warmup_s]
        return {
            "fps": self.n / el,
            "mean_infer_ms": self.infer_ms / max(self.n, 1),
            "mean_cpu_percent": float(np.mean(self.cpu)) if self.cpu else 0.0,
            "mean_gpu_util": float(np.mean([x[1] for x in s])) if s else 0.0,
            "mean_decoder_util": float(np.mean([x[2] for x in s])) if s else 0.0,
            "mean_power_w": float(np.mean([x[3] for x in s])) if s else 0.0,
            "persons_per_frame": self.persons / max(self.n, 1),
            "frames": self.n,
        }


def run_ultra(name, frames, yolo, duration, warmup):
    """Old path: host numpy frame -> Ultralytics predict()."""
    m = Meter(name, warmup)
    for frame in frames:
        t0 = time.perf_counter()
        r = yolo.predict(frame, device=0, imgsz=IMGSZ, classes=[PERSON], verbose=False)[0]
        n = len(r.boxes)  # boxes already on host after predict()
        if m.tick((time.perf_counter() - t0) * 1000, n) >= duration:
            break
    return m.finish()


def run_gpu(name, items, backend, nms_fn, duration, warmup):
    """GPU path: preprocessed device tensor -> TensorRT engine -> GPU NMS -> boxes to host."""
    m = Meter(name, warmup)
    for x, meta, hw, ev in items:
        if ev is not None:
            torch.cuda.current_stream().wait_event(ev)
        t0 = time.perf_counter()
        pred = backend(x)
        pred = pred[0] if isinstance(pred, (list, tuple)) else pred
        det = postprocess_gpu(pred, meta, hw, nms_fn)  # .cpu() syncs, so t1 - t0 is real
        if m.tick((time.perf_counter() - t0) * 1000, len(det)) >= duration:
            break
    return m.finish()


def run_arm(arm, path, yolo, backend, nms_fn, duration, warmup, label):
    if arm == "cpu_ultra":
        return run_ultra(label, cpu_decode_frames(path), yolo, duration, warmup)
    if arm == "nvdec_old_ultra":
        return run_ultra(label, nvdec_decode_frames(path), yolo, duration, warmup)
    if arm == "cpu_gpupre":
        return run_gpu(label, sync_gpu_items(cpu_device_frames(path)), backend, nms_fn, duration, warmup)
    if arm == "nvdec_zc":
        frames = nvdec_device_frames(path, torch.cuda.current_stream())
        return run_gpu(label, sync_gpu_items(frames), backend, nms_fn, duration, warmup)
    if arm == "cpu_gpupre_thr":
        s = torch.cuda.Stream()
        items = threaded_gpu_items(lambda: cpu_device_frames(path), s)
        return run_gpu(label, items, backend, nms_fn, duration, warmup)
    if arm == "nvdec_zc_thr":
        s = torch.cuda.Stream()
        items = threaded_gpu_items(lambda: nvdec_device_frames(path, s), s)
        return run_gpu(label, items, backend, nms_fn, duration, warmup)
    raise ValueError(arm)


# --------------------------------------------------------------------------- charts

def plot(results, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = sorted({r["model"] for r in results}, key=DEFAULT_MODELS.index)
    arms = [a for a in ARMS if any(r["arm"] == a for r in results)]
    colors = ["#9E9E9E", "#E45756", "#4C78A8", "#54A24B", "#72B7B2", "#2E7D32"]
    for key, ylabel, fname in [
        ("fps", "End-to-end fps (decode + detect)", "zero_copy_fps.png"),
        ("mean_cpu_percent", "Process CPU % (100 % = 1 core)", "zero_copy_cpu.png"),
    ]:
        fig, ax = plt.subplots(figsize=(11, 5))
        width = 0.8 / len(arms)
        x = np.arange(len(models))
        for i, arm in enumerate(arms):
            vals = [next((r[key] for r in results if r["model"] == m and r["arm"] == arm), 0) for m in models]
            bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=arm, color=colors[ARMS.index(arm)])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{m} (TRT FP16)" for m in models])
        ax.set_ylabel(ylabel)
        ax.set_title(f"Frame path comparison -- {results[0]['file']}")
        ax.legend(fontsize=8, ncol=3)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=130)
        plt.close(fig)


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", nargs="+", default=DEFAULT_FILES)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    ap.add_argument("--duration", type=float, default=15.0)
    ap.add_argument("--warmup", type=float, default=3.0)
    args = ap.parse_args()

    from ultralytics import YOLO
    from ultralytics.nn.autobackend import AutoBackend
    from ultralytics.utils.nms import non_max_suppression

    assert torch.cuda.is_available()
    torch.cuda.set_device(0)
    torch.zeros(1, device="cuda")  # make torch's primary context current for PyNvVideoCodec
    print(f"Device: {torch.cuda.get_device_name(0)}  torch {torch.__version__}  PyNvVideoCodec {nvc.__version__ if hasattr(nvc, '__version__') else ''}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for model in args.models:
        engine = MODEL_DIR / f"{model}_fp16_{IMGSZ}.engine"
        assert engine.exists(), f"{engine} missing -- run trt_benchmark.py once to export it"
        yolo = YOLO(str(engine), task="detect")
        backend = AutoBackend(str(engine), device=torch.device("cuda:0"), verbose=False)
        backend(torch.zeros(1, 3, IMGSZ, IMGSZ, device="cuda"))  # warm the context
        for fname in args.files:
            path = FOOTAGE_DIR / fname
            if not path.exists():
                print(f"SKIP {fname}: not found")
                continue
            for arm in args.arms:
                label = f"{arm}+{model}"
                print(f"\n=== {fname} | {label} ===")
                r = run_arm(arm, path, yolo, backend, non_max_suppression, args.duration, args.warmup, label)
                r.update(file=fname, model=model, arm=arm)
                results.append(r)
                print(f"  -> {r['fps']:6.1f} fps | {r['mean_infer_ms']:5.2f} ms infer | "
                      f"{r['mean_cpu_percent']:6.1f}% CPU | GPU {r['mean_gpu_util']:4.1f}% | "
                      f"NVDEC {r['mean_decoder_util']:4.1f}% | {r['persons_per_frame']:.2f} persons/frame")
                torch.cuda.synchronize()

    cols = ["file", "model", "arm", "fps", "mean_infer_ms", "mean_cpu_percent", "mean_gpu_util",
            "mean_decoder_util", "mean_power_w", "persons_per_frame", "frames"]
    out = OUT_DIR / "zero_copy_summary.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in results:
            w.writerow({k: r[k] for k in cols})
    plot(results, CHART_DIR)
    print(f"\nSummary: {out}\nCharts : {CHART_DIR}/zero_copy_*.png")


if __name__ == "__main__":
    main()
