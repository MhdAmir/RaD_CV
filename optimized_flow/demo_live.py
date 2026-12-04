#!/usr/bin/env python3
"""
Live demo: 8 cameras -> NVDEC -> batched TensorRT -> mosaic with boxes + metrics panel.

The viewer only watches live_pipeline.Pipeline; switching it off (Space) leaves the pipeline
exactly as it runs in production. Display cost is kept off the inference path:

    pipeline thread, at most --display-fps times a second:
        crop each camera's letterboxed model input (already on the GPU), resize into its tile of a
        GPU mosaic, start ONE async copy of the mosaic into pinned host memory, hand it over
    main thread (this file):
        wait for that copy, draw boxes (cv2, microseconds), draw the panel, imshow

Keys:
    C  CPU decode (cv2)          N  NVDEC zero-copy         T  NVDEC threaded (C++ decode thread)
    1  yolo11n   2  yolo11s   3  yolo11m                 B  batch: dynamic <-> 1
    Space  display on/off        Q / Esc  quit

Usage:
    python demo_live.py                                   # 8 cameras x 25 fps, yolo11m, dynamic batch
    python demo_live.py --model yolo11s --display-size 1920x1080
    python demo_live.py --offscreen --duration 20 --save-frame demo.png   # no window (testing)
"""
import argparse
import math
import queue
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from live_pipeline import (DECODER_LABEL, MODELS, Pipeline, add_common_args, format_line,
                           resolve_sources)

BOX = (80, 220, 60)        # BGR green
INK = (235, 235, 235)
INK2 = (160, 160, 160)
WARN = (60, 170, 250)      # BGR orange
BAD = (70, 70, 230)        # BGR red
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Mosaic:
    """GPU-side compositor, driven from the pipeline thread through Pipeline.on_batch."""

    def __init__(self, n_cams, names, size, fps):
        self.W, self.H = size
        self.cols = math.ceil(math.sqrt(n_cams + 1))           # +1 tile for the metrics panel
        self.rows = math.ceil((n_cams + 1) / self.cols)
        self.tw, self.th = self.W // self.cols, self.H // self.rows
        self.names = names
        self.period = 1.0 / fps
        self.enabled = True
        self.latest = {}                                       # cam -> newest Result
        self.canvas = torch.zeros((self.H, self.W, 3), dtype=torch.uint8, device="cuda")
        self.host = [torch.empty((self.H, self.W, 3), dtype=torch.uint8).pin_memory() for _ in range(3)]
        self.k = 0
        self.t_next = 0.0
        self.out = queue.Queue(maxsize=1)

    def tile_origin(self, cam):
        r, c = divmod(cam, self.cols)
        return c * self.tw, r * self.th

    def panel_origin(self):
        return self.tile_origin(len(self.names))

    def on_batch(self, results):
        for r in results:
            self.latest[r.cam] = r
        now = time.perf_counter()
        if not self.enabled or now < self.t_next:
            return
        self.t_next = now + self.period
        tiles = {}
        with torch.no_grad():
            for cam, r in self.latest.items():
                m = r.meta
                crop = r.model_input[:, m.top:m.top + m.nh, m.left:m.left + m.nw].unsqueeze(0).float()
                s = min(self.tw / m.nw, self.th / m.nh)
                ow, oh = max(1, int(m.nw * s)), max(1, int(m.nh * s))
                img = F.interpolate(crop, size=(oh, ow), mode="bilinear", align_corners=False)[0]
                img = img.mul_(255).clamp_(0, 255).to(torch.uint8).flip(0).permute(1, 2, 0)  # RGB -> BGR, HWC
                x0, y0 = self.tile_origin(cam)
                ox, oy = x0 + (self.tw - ow) // 2, y0 + (self.th - oh) // 2
                self.canvas[oy:oy + oh, ox:ox + ow] = img
                tiles[cam] = (ox, oy, m.gain * s, r.dets)
            buf = self.host[self.k]
            self.k = (self.k + 1) % len(self.host)
            buf.copy_(self.canvas, non_blocking=True)  # the one device->host copy for display
            ev = torch.cuda.Event()
            ev.record()
        try:
            self.out.get_nowait()
        except queue.Empty:
            pass
        self.out.put_nowait((buf, ev, tiles))


def put(img, text, org, scale=0.45, color=INK, thick=1):
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def label(img, text, org, scale=0.42, color=INK):
    """Text on a small dark bar, readable on any background. (No black outline: OpenCV 5's font
    engine changes glyph width with thickness, so an outline drawn thicker no longer lines up.)"""
    (w, h), base = cv2.getTextSize(text, FONT, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 3, y - h - 3), (x + w + 3, y + base + 1), (20, 20, 20), -1)
    put(img, text, org, scale, color)


def draw_tiles(img, mosaic, tiles, snap):
    per_cam = snap.get("fps_per_cam", [])
    for cam, (ox, oy, k, dets) in tiles.items():
        for x1, y1, x2, y2, conf, _ in dets:
            cv2.rectangle(img, (int(ox + x1 * k), int(oy + y1 * k)), (int(ox + x2 * k), int(oy + y2 * k)), BOX, 2)
        x0, y0 = mosaic.tile_origin(cam)
        fps = per_cam[cam] if cam < len(per_cam) else 0.0
        label(img, f"cam{cam + 1} {mosaic.names[cam][:18]}", (x0 + 6, y0 + 18))
        label(img, f"{len(dets)} orang  {fps:4.1f} fps", (x0 + 6, y0 + 38), color=INK2)
    for c in range(1, mosaic.cols):
        cv2.line(img, (c * mosaic.tw, 0), (c * mosaic.tw, mosaic.H), (40, 40, 40), 1)
    for r in range(1, mosaic.rows):
        cv2.line(img, (0, r * mosaic.th), (mosaic.W, r * mosaic.th), (40, 40, 40), 1)


def draw_panel(img, mosaic, snap, disp_fps):
    x0, y0 = mosaic.panel_origin()
    w, h = mosaic.tw, mosaic.th
    img[y0:y0 + h, x0:x0 + w] = (24, 24, 24)
    lh = max(14, (h - 10) // 12)
    sc = min(0.48, lh / 34)
    batch = "dinamis <=8" if snap["batch"] == "dynamic" else "1 (statis)"
    if snap["batch"] == "dynamic":
        batch += f", tunggu {snap['max_wait_ms']:.0f} ms"
    drop = snap["drop_pct"]
    lines = [
        (f"{DECODER_LABEL[snap['decoder']]}", INK, 1),
        (f"{snap['model']} | batch {batch}", INK, 1),
        (f"fps     {snap['fps']:6.1f} / {snap['target_fps']:.0f}", INK, 1),
        (f"min/cam {snap['fps_min_cam']:6.1f}", INK2, 1),
        (f"drop    {drop:5.1f} %", BAD if drop > 2 else (WARN if drop > 0.5 else INK2), 1),
        (f"latency p50 {snap['lat_p50']:5.1f}  p95 {snap['lat_p95']:5.1f} ms", INK2, 1),
        (f"batch rata-rata {snap['batch_avg']:4.1f}", INK2, 1),
        (f"CPU {snap.get('cpu', 0):5.0f} %   GPU {snap.get('gpu', 0):3.0f} %", INK, 1),
        (f"NVDEC {snap.get('nvdec', 0):3.0f} %  VRAM {snap.get('vram_gb', 0):3.1f} GB  {snap.get('power_w', 0):3.0f} W", INK2, 1),
        (f"tampilan {'ON ' if mosaic.enabled else 'OFF'} {disp_fps:4.1f} fps", INK2, 1),
    ]
    status = snap["status"] or ("; ".join(snap["errors"])[:60] if snap["errors"] else "")
    if status:
        lines.append((status, WARN, 1))
    y = y0 + lh
    for text, color, thick in lines:
        put(img, text, (x0 + 8, y), sc, color, thick)
        y += lh
    put(img, "C/N/T decoder  1-3 model  B batch", (x0 + 8, y0 + h - lh - 2), sc * 0.9, INK2)
    put(img, "Spasi tampilan  Q keluar", (x0 + 8, y0 + h - 6), sc * 0.9, INK2)


KEYS = {
    ord("c"): ("decoder", "cpu"), ord("n"): ("decoder", "nvdec"), ord("t"): ("decoder", "threaded"),
    ord("1"): ("model", MODELS[0]), ord("2"): ("model", MODELS[1]), ord("3"): ("model", MODELS[2]),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--display-size", default="1280x720", help="WxH of the window, e.g. 1920x1080 for a projector")
    ap.add_argument("--display-fps", type=float, default=15.0)
    ap.add_argument("--no-show", action="store_true", help="headless: pipeline only, print metrics")
    ap.add_argument("--offscreen", action="store_true", help="render everything but never open a window")
    ap.add_argument("--save-frame", help="write the last rendered frame to this PNG on exit")
    ap.add_argument("--no-preload", action="store_true",
                    help="load engines on first use (cameras pause ~1-2 s per switch) instead of at start")
    args = ap.parse_args()

    sources = resolve_sources(args.sources, args.streams)
    pipe = Pipeline(sources, args.decoder, args.model, args.batch, args.fps, args.max_wait_ms)
    W, H = (int(v) for v in args.display_size.lower().split("x"))
    names = [s.rsplit("/", 1)[-1].rsplit(".", 1)[0] for s in sources]
    mosaic = None if args.no_show else Mosaic(len(sources), names, (W, H), args.display_fps)
    if mosaic:
        pipe.on_batch = mosaic.on_batch
    if not args.no_preload:
        print("memuat semua engine (model x batch) supaya ganti mode saat demo instan ...", flush=True)
        pipe.preload()
    pipe.start()

    window = "CCTV live -- NVDEC + TensorRT"
    if mosaic and not args.offscreen:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(window, W, H)

    t0 = time.time()
    last_print = 0.0
    shown, disp_fps, t_disp = 0, 0.0, time.perf_counter()
    frame = np.zeros((H, W, 3), np.uint8)
    tiles = {}
    try:
        while not args.duration or time.time() - t0 < args.duration:
            snap = pipe.snapshot()
            if mosaic is None:
                time.sleep(1.0)
                print(format_line(snap), flush=True)
                continue

            if mosaic.enabled:
                try:
                    buf, ev, tiles = mosaic.out.get(timeout=0.1)
                    ev.synchronize()
                    frame = buf.numpy().copy()  # buffers rotate; take our own copy before drawing
                    shown += 1
                except queue.Empty:
                    pass
                draw_tiles(frame, mosaic, tiles, snap)
            else:
                time.sleep(0.1)
                frame[:] = 12
                put(frame, "Tampilan OFF -- pipeline tetap berjalan", (20, 40), 0.7, INK2)
            now = time.perf_counter()
            if now - t_disp >= 1.0:
                disp_fps, shown, t_disp = shown / (now - t_disp), 0, now
            draw_panel(frame, mosaic, snap, disp_fps)

            if time.time() - last_print >= 1.0:
                last_print = time.time()
                print(format_line(snap) + f" | tampilan {disp_fps:4.1f} fps", flush=True)

            if args.offscreen:
                continue
            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in KEYS:
                pipe.request(*KEYS[key])
            elif key == ord("b"):
                pipe.request("batch", "1" if pipe.cfg["batch"] == "dynamic" else "dynamic")
            elif key == ord(" "):
                mosaic.enabled = not mosaic.enabled
    except KeyboardInterrupt:
        pass
    finally:
        pipe.stop()
        if args.save_frame and mosaic:
            cv2.imwrite(args.save_frame, frame)
            print(f"saved {args.save_frame}")
        if mosaic and not args.offscreen:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
