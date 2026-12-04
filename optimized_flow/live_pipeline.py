#!/usr/bin/env python3
"""
Live multi-camera detection pipeline: decode -> batch -> TensorRT -> boxes.

Frames stay on the GPU end to end; only the detections (n x 6 floats per frame)
come back to the host. No display code lives here: demo_live.py is an optional
viewer that subscribes through Pipeline.on_batch, so the numbers it shows are
the numbers this pipeline produces headless.

    camera thread (one per source)            pipeline thread
    ------------------------------            ---------------
    decode (NVDEC / cv2 / threaded NVDEC)     gather the newest frame of every camera,
    letterbox to 640x640 on the GPU            waiting at most --max-wait-ms
    pace to the camera fps (files)            concatenate into one batch (single kernel)
    publish newest frame, drop the old one    TensorRT (dynamic batch 1..8, or batch 1)
                                              NMS on the GPU, ONE copy of the boxes to host
                                              -> on_batch(results)

Engines in models/ (built from the .pt files, see docs/KESIMPULAN.md and tools/build_dyn_engine.py):
    <model>_fp16_640_dyn8.engine   dynamic batch 1..8, used by batch mode "dynamic"
    <model>_fp16_640.engine        static batch 1, used by batch mode "1"

Headless run (prints metrics every second):
    python live_pipeline.py --streams 8 --fps 25 --model yolo11m --duration 30
"""
import argparse
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as F

MODEL_DIR = Path(__file__).resolve().parent / "models"
FOOTAGE_DIR = Path("/home/amir/cctv-dev-temp")
DEFAULT_SOURCES = [
    "DEV_Gerbang_Depan_2.mp4", "DEV_Gerbang_Depan_3.mp4", "office.mp4", "road.mp4", "people-walking_c.mp4",
]
MODELS = ("yolo11n", "yolo11s", "yolo11m")
DECODERS = ("nvdec", "threaded", "cpu")
DECODER_LABEL = {"nvdec": "NVDEC zero-copy", "threaded": "NVDEC threaded (C++)", "cpu": "CPU decode (cv2)"}
BATCH_MODES = ("dynamic", "1")
IMGSZ = 640
PERSON = 0
CONF, IOU = 0.25, 0.7  # Ultralytics predict() defaults
PAD = 114 / 255.0


def engine_path(model, batch_mode):
    return MODEL_DIR / f"{model}_fp16_{IMGSZ}{'_dyn8' if batch_mode == 'dynamic' else ''}.engine"


def resolve_sources(sources, streams):
    """File names are looked up in FOOTAGE_DIR; URLs pass through. Repeats round-robin up to `streams`."""
    out = []
    for s in sources:
        p = Path(s)
        if "://" in s:
            out.append(s)
        elif p.exists():
            out.append(str(p))
        else:
            out.append(str(FOOTAGE_DIR / s))
    if streams:
        out = [out[i % len(out)] for i in range(streams)]
    return out


# --------------------------------------------------------------------------- cameras

@dataclass
class Frame:
    cam: int
    x: torch.Tensor        # (1, 3, 640, 640) letterboxed model input on the GPU
    meta: "Meta"
    ready: torch.cuda.Event
    t_ready: float         # perf_counter when the frame was published


class Camera(threading.Thread):
    """Decodes one source and always offers only its newest frame (a live camera never waits)."""

    def __init__(self, idx, source, decoder, fps, ctx, dtype):
        super().__init__(daemon=True, name=f"cam{idx}")
        self.idx, self.source, self.decoder, self.ctx, self.dtype = idx, source, decoder, ctx, dtype
        self.is_file = "://" not in source
        self.name = Path(source).stem if self.is_file else source
        self.fps = fps if (fps and self.is_file) else self._native_fps()
        self.slot = queue.Queue(maxsize=1)
        self.stop_ev = threading.Event()
        self.produced = 0
        self.dropped = 0
        self.error = None

    def _native_fps(self):
        import cv2

        cap = cv2.VideoCapture(self.source)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        return fps if fps and fps < 200 else 25.0

    # -- frame generators: each yields (H, W, 3) uint8 RGB cuda tensors. NVDEC ones alias a decoder
    #    surface that is only valid until the next decode call: run() letterboxes it into a fresh
    #    tensor on the same CUDA stream before asking for the next frame, so no extra copy is needed.

    def _nvdec(self, stream):
        import PyNvVideoCodec as nvc

        while not self.stop_ev.is_set():
            demuxer = nvc.CreateDemuxer(self.source)
            dec = nvc.CreateDecoder(
                gpuid=0, codec=demuxer.GetNvCodecId(), cudacontext=int(self.ctx),
                cudastream=stream.cuda_stream, usedevicememory=True,
                outputColorType=nvc.OutputColorType.RGB,
            )
            got = False
            for pkt in demuxer:
                for fr in dec.Decode(pkt):
                    got = True
                    yield torch.from_dlpack(fr)
                if self.stop_ev.is_set():
                    return
            if not (got and self.is_file):
                return

    def _threaded(self, stream):
        """Decode runs in PyNvVideoCodec's own C++ thread, outside the Python GIL."""
        import PyNvVideoCodec as nvc

        while not self.stop_ev.is_set():
            td = nvc.CreateThreadedDecoder(
                self.source, bufferSize=4, gpuid=0, cudaContext=int(self.ctx),
                cudaStream=stream.cuda_stream, useDeviceMemory=True, decoderCacheSize=1,
                outputColorType=nvc.OutputColorType.RGB,
            )
            got = False
            while not self.stop_ev.is_set():
                frames = td.get_batch_frames(1)
                if not frames:
                    break
                for fr in frames:
                    got = True
                    yield torch.from_dlpack(fr)
                # the C++ decode thread is not ordered with our stream: finish reading its surface
                # before handing the buffer back with the next get_batch_frames()
                stream.synchronize()
            td.end()
            if not (got and self.is_file):
                return

    def _cpu(self, stream):
        import cv2

        while not self.stop_ev.is_set():
            cap = cv2.VideoCapture(self.source)
            got = False
            while not self.stop_ev.is_set():
                ok, bgr = cap.read()
                if not ok:
                    break
                got = True
                yield torch.from_numpy(bgr).to("cuda").flip(-1)  # upload, BGR -> RGB on the GPU
            cap.release()
            if not (got and self.is_file):
                return

    def _publish(self, frame):
        try:
            self.slot.put_nowait(frame)
        except queue.Full:
            try:
                self.slot.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass  # the pipeline took it in between
            self.slot.put_nowait(frame)

    def run(self):
        from cuda.bindings import driver

        driver.cuCtxSetCurrent(self.ctx)
        torch.cuda.set_device(0)
        stream = torch.cuda.Stream()
        gen = {"nvdec": self._nvdec, "threaded": self._threaded, "cpu": self._cpu}[self.decoder]
        period = 1.0 / self.fps
        t_next = time.perf_counter()
        try:
            with torch.cuda.stream(stream):
                for rgb in gen(stream):
                    if self.stop_ev.is_set():
                        return
                    x, metas = letterbox_batch([rgb], self.dtype)  # runs here, in parallel per camera
                    ev = torch.cuda.Event()
                    ev.record(stream)
                    if self.is_file:  # replay a file at camera speed
                        t_next += period
                        delay = t_next - time.perf_counter()
                        if delay > 0:
                            time.sleep(delay)
                        else:
                            t_next = time.perf_counter()  # fell behind: do not burst
                    self.produced += 1
                    self._publish(Frame(self.idx, x, metas[0], ev, time.perf_counter()))
        except Exception as e:  # surfaced in metrics instead of killing the demo
            self.error = f"{type(e).__name__}: {e}"


# --------------------------------------------------------------------------- GPU pre/post

@dataclass
class Meta:
    gain: float
    left: int
    top: int
    h: int
    w: int
    nh: int
    nw: int


def letterbox_batch(images, dtype):
    """list of (H, W, 3) uint8 RGB cuda -> (B, 3, 640, 640) in [0, 1], one resize per distinct input size."""
    out = torch.full((len(images), 3, IMGSZ, IMGSZ), PAD, device="cuda", dtype=dtype)
    metas = [None] * len(images)
    groups = {}
    for i, im in enumerate(images):
        groups.setdefault(tuple(im.shape[:2]), []).append(i)
    for (h, w), idxs in groups.items():
        gain = min(IMGSZ / h, IMGSZ / w)
        nh, nw = round(h * gain), round(w * gain)
        top, left = round((IMGSZ - nh) / 2 - 0.1), round((IMGSZ - nw) / 2 - 0.1)
        x = torch.stack([images[i] for i in idxs]).permute(0, 3, 1, 2).float()
        x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False).div_(255.0)
        if len(idxs) == len(images):
            out[:, :, top:top + nh, left:left + nw] = x.to(dtype)
        else:
            out[torch.tensor(idxs, device="cuda"), :, top:top + nh, left:left + nw] = x.to(dtype)
        for i in idxs:
            metas[i] = Meta(gain, left, top, h, w, nh, nw)
    return out, metas


class Detector:
    def __init__(self, model, batch_mode):
        from ultralytics.nn.autobackend import AutoBackend
        from ultralytics.utils.nms import non_max_suppression

        path = engine_path(model, batch_mode)
        if not path.exists():
            raise FileNotFoundError(f"{path.name} missing -- build it first (see tools/build_dyn_engine.py)")
        self.model, self.batch_mode = model, batch_mode
        self.backend = AutoBackend(str(path), device=torch.device("cuda:0"), verbose=False)
        self.dtype = torch.half if self.backend.fp16 else torch.float32
        self.max_batch = 8 if batch_mode == "dynamic" else 1
        self.nms = non_max_suppression
        for b in {1, self.max_batch}:  # warm the TensorRT contexts / shape profiles
            self.backend(torch.zeros(b, 3, IMGSZ, IMGSZ, device="cuda", dtype=self.dtype))

    def __call__(self, x):
        pred = self.backend(x)
        pred = pred[0] if isinstance(pred, (list, tuple)) else pred
        return self.nms(pred, CONF, IOU, classes=[PERSON], max_det=300)


# --------------------------------------------------------------------------- metrics

class Metrics:
    """Sliding-window throughput/latency + NVML/psutil hardware sampling (no nvidia-smi subprocess)."""

    WINDOW = 5.0

    def __init__(self, cams_fn):
        import pynvml

        self.cams_fn = cams_fn
        self.lock = threading.Lock()
        self.done = deque()     # (t_done, cam, latency_ms)
        self.batches = deque()  # (t, batch_size)
        self.counters = deque()  # (t, produced, dropped)
        self.hw = {}
        self.proc = psutil.Process()
        self.proc.cpu_percent(None)
        pynvml.nvmlInit()
        self.nvml = pynvml
        self.dev = pynvml.nvmlDeviceGetHandleByIndex(0)
        self._stop = threading.Event()
        threading.Thread(target=self._sample, daemon=True, name="metrics").start()

    def reset(self):
        with self.lock:
            self.done.clear()
            self.batches.clear()
            self.counters.clear()

    def add(self, results, batch_sizes):
        now = time.perf_counter()
        with self.lock:
            for r in results:
                self.done.append((r.t_done, r.cam, (r.t_done - r.t_ready) * 1000.0))
            for b in batch_sizes:
                self.batches.append((now, b))

    def _sample(self):
        nv, dev = self.nvml, self.dev
        while not self._stop.is_set():
            try:
                util = nv.nvmlDeviceGetUtilizationRates(dev)
                self.hw = {
                    "cpu": self.proc.cpu_percent(None),
                    "gpu": util.gpu,
                    "nvdec": nv.nvmlDeviceGetDecoderUtilization(dev)[0],
                    "vram_gb": nv.nvmlDeviceGetMemoryInfo(dev).used / 2**30,
                    "power_w": nv.nvmlDeviceGetPowerUsage(dev) / 1000.0,
                }
            except Exception:
                pass
            cams = self.cams_fn()
            with self.lock:
                self.counters.append((time.perf_counter(), sum(c.produced for c in cams),
                                      sum(c.dropped for c in cams)))
            time.sleep(0.5)

    def snapshot(self, n_cams):
        now = time.perf_counter()
        lo = now - self.WINDOW
        with self.lock:
            for dq in (self.done, self.batches, self.counters):
                while dq and dq[0][0] < lo:
                    dq.popleft()
            done = list(self.done)
            batches = [b for _, b in self.batches]
            cnt = list(self.counters)
        span = min(self.WINDOW, max(now - done[0][0], 1e-3)) if done else self.WINDOW
        per_cam = np.zeros(n_cams)
        for _, cam, _ in done:
            if cam < n_cams:
                per_cam[cam] += 1
        lat = np.array([l for _, _, l in done]) if done else np.zeros(1)
        produced = cnt[-1][1] - cnt[0][1] if len(cnt) > 1 else 0
        dropped = cnt[-1][2] - cnt[0][2] if len(cnt) > 1 else 0
        return {
            "fps": len(done) / span,
            "fps_min_cam": per_cam.min() / span if n_cams else 0.0,
            "fps_per_cam": per_cam / span,
            "lat_p50": float(np.percentile(lat, 50)),
            "lat_p95": float(np.percentile(lat, 95)),
            "batch_avg": float(np.mean(batches)) if batches else 0.0,
            "drop_pct": 100.0 * dropped / produced if produced else 0.0,
            **self.hw,
        }

    def close(self):
        self._stop.set()


# --------------------------------------------------------------------------- pipeline

@dataclass
class Result:
    cam: int
    dets: np.ndarray       # (n, 6) x1 y1 x2 y2 conf cls, in source-frame pixels
    t_ready: float
    t_done: float
    model_input: torch.Tensor  # (3, 640, 640) letterboxed input on the GPU -- what the viewer shows
    meta: Meta


class Pipeline:
    def __init__(self, sources, decoder="nvdec", model="yolo11m", batch_mode="dynamic", fps=25.0,
                 max_wait_ms=5.0):
        torch.cuda.set_device(0)
        torch.zeros(1, device="cuda")  # make torch's primary context current for PyNvVideoCodec
        from cuda.bindings import driver

        self.ctx = driver.cuCtxGetCurrent()[1]
        self.sources = sources
        self.fps = fps
        self.max_wait = max_wait_ms / 1000.0
        self.cfg = {"decoder": decoder, "model": model, "batch": batch_mode}
        self.cams = []
        self.detectors = {}
        self.cmds = queue.Queue()
        self.dtype = torch.float32  # engine input dtype, set by the first Detector
        self.on_batch = None  # callback(list[Result]) run in the pipeline thread; must be cheap
        self.status = ""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="pipeline")
        self.metrics = Metrics(lambda: list(self.cams))

    # -- control (thread-safe: requests are applied by the pipeline thread between batches) --

    def request(self, key, value):
        self.cmds.put((key, value))

    def start(self):
        self._detector()
        self._start_cams()
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)
        self._stop_cams()
        self.metrics.close()

    def snapshot(self):
        s = self.metrics.snapshot(len(self.sources))
        s.update(self.cfg)
        s["max_wait_ms"] = self.max_wait * 1000.0
        s["target_fps"] = sum(c.fps for c in self.cams)
        s["errors"] = [f"cam{c.idx}: {c.error}" for c in self.cams if c.error]
        s["status"] = self.status
        return s

    # -- internals --

    def _detector(self, key=None):
        key = key or (self.cfg["model"], self.cfg["batch"])
        if key not in self.detectors:
            # Ultralytics captures a CUDA graph while loading a static engine; any CUDA call from a
            # camera thread during that capture invalidates it. So cameras pause while we load.
            running = any(c.is_alive() for c in self.cams)
            if running:
                self._stop_cams()
            self.status = f"memuat {key[0]} batch={key[1]} ..."
            try:
                self.detectors[key] = Detector(*key)
                self.dtype = self.detectors[key].dtype
            finally:
                self.status = ""
                if running:
                    self._start_cams()
        return self.detectors[key]

    def preload(self, models=MODELS, batch_modes=BATCH_MODES):
        """Load every engine up front (before cameras start) so switching during a demo is instant."""
        for m in models:
            for b in batch_modes:
                if engine_path(m, b).exists():
                    self._detector((m, b))
        return self

    def _start_cams(self):
        self.cams = [Camera(i, s, self.cfg["decoder"], self.fps, self.ctx, self.dtype)
                     for i, s in enumerate(self.sources)]
        for c in self.cams:
            c.start()

    def _stop_cams(self):
        for c in self.cams:
            c.stop_ev.set()
        for c in self.cams:
            c.join(timeout=3)

    def _apply_cmds(self):
        while True:
            try:
                key, val = self.cmds.get_nowait()
            except queue.Empty:
                return
            if val == self.cfg.get(key):
                continue
            self.cfg[key] = val
            if key == "decoder":
                self.status = f"ganti decoder -> {DECODER_LABEL[val]} ..."
                self._stop_cams()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()  # hand the old path's cached frame buffers back to the driver
                self._start_cams()
                self.status = ""
            else:
                try:
                    self._detector()
                except FileNotFoundError as e:
                    self.status = str(e)
            self.metrics.reset()

    def _gather(self, wait):
        """Newest frame of every camera; once the first arrives, wait at most `wait` s for the rest."""
        got = {}
        t_first = None
        while not self._stop.is_set():
            for c in self.cams:
                if c.idx not in got:
                    try:
                        got[c.idx] = c.slot.get_nowait()
                    except queue.Empty:
                        pass
            if len(got) == len(self.cams):
                break
            if got:
                now = time.perf_counter()
                t_first = t_first or now
                if now - t_first >= wait:
                    break
                time.sleep(0.0002)
            else:
                time.sleep(0.0005)
        return list(got.values())

    def _loop(self):
        while not self._stop.is_set():
            self._apply_cmds()
            try:
                det = self._detector()
                frames = self._gather(self.max_wait if det.max_batch > 1 else 0.0)
                if frames:
                    self._run_batch(det, frames)
            except FileNotFoundError as e:
                self.status = str(e)
                time.sleep(0.2)
            except Exception as e:  # keep the demo alive; show the error in the panel / log
                self.status = f"ERROR {type(e).__name__}: {e}"[:200]
                time.sleep(0.5)

    def _run_batch(self, det, frames):
        cur = torch.cuda.current_stream()
        for f in frames:
            cur.wait_event(f.ready)        # decode + letterbox on the camera's stream is finished
            f.x.record_stream(cur)         # keep the caching allocator from reusing it early

        results, sizes = [], []
        for i in range(0, len(frames), det.max_batch):
            chunk = frames[i:i + det.max_batch]
            x = torch.cat([f.x for f in chunk]) if len(chunk) > 1 else chunk[0].x
            metas = [f.meta for f in chunk]
            dets = det(x)
            counts = [d.shape[0] for d in dets]
            host = torch.cat(dets).float().cpu().numpy()  # the only device->host copy (and sync)
            t_done = time.perf_counter()
            off = 0
            for k, (f, m) in enumerate(zip(chunk, metas)):
                d = host[off:off + counts[k]].copy()
                off += counts[k]
                d[:, [0, 2]] = ((d[:, [0, 2]] - m.left) / m.gain).clip(0, m.w)
                d[:, [1, 3]] = ((d[:, [1, 3]] - m.top) / m.gain).clip(0, m.h)
                results.append(Result(f.cam, d, f.t_ready, t_done, x[k], m))
            sizes.append(len(chunk))
        self.metrics.add(results, sizes)
        if self.on_batch is not None:
            self.on_batch(results)


# --------------------------------------------------------------------------- headless

def format_line(s):
    return (f"{DECODER_LABEL[s['decoder']]:20s} {s['model']} batch={s['batch']:7s} | "
            f"fps {s['fps']:6.1f}/{s['target_fps']:.0f} min/cam {s['fps_min_cam']:5.1f} | "
            f"drop {s['drop_pct']:4.1f}% | lat p50/p95 {s['lat_p50']:5.1f}/{s['lat_p95']:5.1f} ms | "
            f"batch {s['batch_avg']:3.1f} | CPU {s.get('cpu', 0):5.0f}% GPU {s.get('gpu', 0):3.0f}% "
            f"NVDEC {s.get('nvdec', 0):3.0f}%")


def add_common_args(ap):
    ap.add_argument("--sources", nargs="+", default=DEFAULT_SOURCES, help="files (looked up in FOOTAGE_DIR) or rtsp:// URLs")
    ap.add_argument("--streams", type=int, default=8, help="number of cameras; sources are reused round-robin")
    ap.add_argument("--fps", type=float, default=25.0, help="replay speed for files (URLs run at their own rate)")
    ap.add_argument("--decoder", choices=DECODERS, default="nvdec")
    ap.add_argument("--model", choices=MODELS, default="yolo11m")
    ap.add_argument("--batch", choices=BATCH_MODES, default="dynamic")
    ap.add_argument("--max-wait-ms", type=float, default=5.0, help="dynamic batching: max wait for more cameras")
    ap.add_argument("--duration", type=float, default=0, help="stop after N seconds (0 = run until Ctrl+C / q)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    args = ap.parse_args()
    p = Pipeline(resolve_sources(args.sources, args.streams), args.decoder, args.model, args.batch,
                 args.fps, args.max_wait_ms).start()
    t0 = time.time()
    try:
        while not args.duration or time.time() - t0 < args.duration:
            time.sleep(1.0)
            s = p.snapshot()
            print(format_line(s) + ("  " + "; ".join(s["errors"]) if s["errors"] else ""), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        p.stop()


if __name__ == "__main__":
    main()
