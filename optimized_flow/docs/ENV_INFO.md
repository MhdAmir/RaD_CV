# Environment Detection (Phase 0)

Detected on **2026-10-15** on the target machine. Fills in the `[FILL IN]` items in
[BRIEF.md](BRIEF.md) §2 and records the state of the software stack before any benchmark runs.

## Machine

| Item | Detected value | Note |
|---|---|---|
| OS | Ubuntu **26.04 LTS** (Resolute Raccoon), kernel 7.0.0-30-generic | Linux native, as the brief assumed. Very new release — see compatibility risks below. |
| CPU | Intel Core **i5-13450HX** — 10 cores / 16 threads, max 4.6 GHz | 6 P-cores + 4 E-cores (Raptor Lake HX). Mid-range, *not* an i9-13900K. |
| RAM | **11.4 GB total** (10 GiB usable); at detection: 8.0 GiB used, 2.9 GiB available, 2.2 GiB of 4 GiB swap in use | **Constraint the brief did not account for.** See risks. |
| Disk | 383 GB total, 169 GB free | Enough for footage variants and engines. |
| GPU | NVIDIA GeForce **RTX 4050 Laptop** (Ada), 6141 MiB VRAM, max SM clock 3105 MHz | Matches brief. |
| GPU power | Current limit **80 W**, default **55 W**, min 5 W, max **105 W** | Brief said 61 W — **incorrect**. Limit is mutable; pin it explicitly before benchmarking. |
| Driver / CUDA | 595.84 / CUDA 13.2 | Matches brief. |
| AC power | On AC (`AC/online = 1`) | |
| Power profile | platform_profile = `performance`, but `powerprofilesctl` = **`power-saver`** | **Must be switched to `performance`** before any run, per brief §2. |
| `nvidia-smi dmon` | Works, reports `pwr gtemp sm mem enc dec jpg ofa mclk pclk fb` | `dec` column gives NVDEC utilisation — the key metric for S1. |

## Software stack — almost nothing is installed

| Component | State |
|---|---|
| CUDA toolkit (`nvcc`) | **Not installed** |
| FFmpeg | **Not installed** (so no `-hwaccel cuda`, no `h264_cuvid`, no `ffprobe`) |
| GStreamer | Core **1.28.2 installed**; `gstreamer1.0-plugins-bad` **not installed** → no `nvcodec` / `nvh264dec` / `nvv4l2decoder` elements |
| DeepStream | **Not installed** (`/opt/nvidia/deepstream` absent) |
| PyTorch / TensorRT / ONNX Runtime / Ultralytics / PyNvVideoCodec / pycuda | **None installed** |
| OpenCV | `opencv-python` **5.0.0.93** (pip wheel) — CPU only, **no CUDA backend**, so `cv2.cudacodec` is unavailable |
| NumPy | 2.5.2 |
| Python | **3.14.4** only (`/usr/bin/python3.14`); no 3.12 or 3.13 present; no venv in the repo |
| `libnvcuvid.so.595.84` | **Present** (driver-provided) → NVDEC is reachable as soon as a user-space consumer exists |

## Sample footage

Found in `/home/amir/cctv-dev-temp/` (git-ignored, not in the repo).

### Real CCTV camera footage — use these for capacity benchmarks

| File | Resolution | fps | Codec | Bitrate | Duration |
|---|---|---|---|---|---|
| `DEV_Gerbang_Depan.mp4` | 1920x1080 | 12 | H.264 | 9.1 Mbps | 70 s |
| `DEV_Gerbang_Depan_2.mp4` | 1920x1080 | 12 | **HEVC** | 1.0 Mbps | 548 s |
| `DEV_Gerbang_Depan_3.mp4` | 1920x1080 | 12 | **HEVC** | 1.0 Mbps | 215 s |
| `DEV_Tangga_Sayap_Kiri.mp4` | 1280x720 | 24.9 | H.264 | 2.6 Mbps | 465 s |

**This changes the throughput target materially.** The brief assumed 6 x 25 fps = 150 fps.
The real cameras are **1080p @ 12 fps** (front gate) and **720p @ 25 fps** (stairs), i.e. a
6-camera load nearer **72-150 fps depending on mix** — and both codecs are in play (H.264 *and*
HEVC), so S1 must test both. Bitrates are low (1-9 Mbps), which favours neither decode path
strongly but does mean decode is unlikely to be the wall.

### Staged scenario clips — phone-camera recordings, not CCTV

1920x1080 @ **60 fps** HEVC, ~13.7 Mbps: `use_phone{,_2,_3,_4,_5}.MOV`, `hold_phone{,_2,_3,_4}.MOV`,
`walk.MOV`, `walk_2.MOV`, and **`out_off_green_lane.MOV`** (45 s — the only Green Lane material found).

These are useful for KPI *rule development* (S7) but **not** for capacity numbers: the viewpoint,
framing and 60 fps rate do not match the deployed cameras. KPI accuracy measured on them will not
transfer to the real cameras without re-validation on `DEV_*` footage.

### Other test clips
`stairs_people.mp4` (**3840x2160** H.264 30 fps, 31 Mbps — useful as a 4K decode stress case),
`stairs.mp4` (900x474), `office.mp4`, `road.mp4`, `street.mp4`, `plant.mp4`.

No labelled ground truth was found anywhere — **no `.json`/`.csv`/`.txt` label files, and no
`.pt`/`.onnx`/`.engine` model weights exist on the machine.**

## Risks and discrepancies to resolve before Part B

1. **RAM is the tightest resource, not VRAM.** 11.4 GB total with ~2.9 GB free and swap already in
   use. Six 1080p decode pipelines with host-side frame buffers, plus a model, plus the OS, will
   contend for this. It also makes CPU-decode variants (which keep frames in host memory) more
   expensive than the brief assumes, and it is an independent argument for keeping frames on the GPU.
   Close other applications before runs and log host RAM alongside the GPU metrics.
2. **Python 3.14 only.** PyTorch, TensorRT, ONNX Runtime and PyNvVideoCodec wheel availability for
   `cp314` must be verified before anything else; if absent, a 3.12 interpreter has to be installed.
   This blocks S2, S3, S4, S5 and S7. Resolve first.
3. **Ubuntu 26.04 + CUDA 13.2 vs DeepStream.** DeepStream release notes historically target
   Ubuntu 22.04/24.04 and specific CUDA versions. If no DeepStream release supports this pairing,
   **S5 cannot run as written** — the custom-vs-DeepStream comparison would need a container, a
   different machine, or to be dropped. (Being verified against NVIDIA's official support matrix.)
4. **Power limit is 80 W now, 55 W by default, 105 W max — and the brief's 61 W figure is wrong.**
   Because the limit is settable, results are not reproducible unless it is pinned. Set it explicitly
   (`nvidia-smi -pl`) and record the value with every run.
5. **Power profile is `power-saver` while on AC.** Switch to `performance` or every number is low.
6. **No CPU-decode baseline tool exists yet.** FFmpeg is absent, and the installed `opencv-python`
   wheel has no CUDA, so the current OpenCV can serve only as the *CPU* decode baseline — a separate
   CUDA-enabled OpenCV build (or a different library) is needed for the `cudacodec` arm of S1.
7. **Repo is written for Windows.** `README.md` documents PowerShell, `py -3.14`, `C:\cctv-dev-temp\`
   and `C:\cctv-insight\ai\models\`. Scripts carry hardcoded Windows paths as top-of-file constants
   and will need porting to the Linux paths above.

## Still needed from the owner

| `[FILL IN]` item | Status |
|---|---|
| Green Lane exact definition and violation rule | **Still unknown.** `out_off_green_lane.MOV` exists but the rule it illustrates is not documented. |
| Hold on Rail — confirm escalator/stairs handrail | **Unconfirmed**; `DEV_Tangga_Sayap_Kiri.mp4` (left-wing stairs) suggests stairs. |
| Camera placement: location, mounting height, angle, distance to subjects | **Still unknown.** |
| Live camera codec/resolution/fps/bitrate | **Partly answered** from recordings (1080p12 H.264+HEVC, 720p25 H.264) — needs confirming that recordings match the live RTSP profiles. |
| Output need: periodic reports vs real-time alerts | **Still unknown.** Determines whether S6 (latency tuning) matters at all. |
| Labelled footage for KPI accuracy | **None found.** S7 cannot produce precision/recall numbers until labels exist. |
| Are all 6 cameras the same model/profile, or mixed? | **Unknown** — the two `DEV_*` sources already differ in resolution, fps and codec. |
