# Part A Research — Multi-Camera CCTV Analytics on an RTX 4050 Laptop

Scope: section 5 of [`BRIEF.md`](./BRIEF.md). Primary sources only; every claim is linked. No benchmarks were run.
Date: 2026-10-15. Environment detected on the target machine, not assumed (see §10).

---

## 0. Executive summary

1. **The §3 "conflict" is not a conflict.** CPU decode wins on raw fps when you have idle cores *and* you want frames in host RGB; NVDEC wins on fps-per-CPU-percent and on keeping frames on the device. The strongest primary data point ([nelux README](https://pypi.org/project/nelux/), i9-13900K/RTX 3090): 1080p → **CPU 2642 fps at 1426 % CPU vs NVDEC 667 fps at 40 % CPU**. ~4× the fps for ~35× the CPU. The brief's working position is confirmed.
2. **Decode throughput is not the bottleneck here.** 6 × 1080p25 = 150 fps ≈ 17 % of NVIDIA's indicative per-NVDEC Ada figure of **903 fps** H.264 1080p [[1]](#s1). The RTX 4050 Laptop (AD107) has **1 NVDEC**, H.264 limited to 8-bit 4:2:0 [[2]](#s2). No 4050-specific fps figure exists anywhere; the 903 is an AD102-class proxy.
3. **DeepStream is NOT blocked by CUDA 13.2.** DeepStream 9.1 requires **CUDA 13.2, driver 595.58.03, TensorRT 10.16.0.72, Ubuntu 24.04**, and lists Ada as supported [[3]](#s3). Driver 595.84 clears it. The real blockers are **host Ubuntu 26.04** and **GStreamer 1.28.2** (spec: 24.04 / 1.24.2) → **run DeepStream in the NGC container**; docker + nvidia-container-toolkit are already installed.
4. **TensorRT is fine.** CUDA minor-version compatibility needs only driver ≥ 580 for any CUDA 13.x build [[4]](#s4); TRT 11.4 is built with CUDA 13.4 and is CUDA-13.x-only, SM ≥ 7.5 [[5]](#s5). But DS 9.1 pins TRT 10.16 → **S5 needs two engines built from one ONNX**, inside and outside the container.
5. **The repo's existing batching verdict is confounded and must be re-run.** [`benchmarks/BENCHMARK_REPORT.md`](../benchmarks/BENCHMARK_REPORT.md) compared batch-1 **FP16** against batch-4/8 **FP32** on a different GPU (4060), and defined batched "latency" as batch-wall-time ÷ batch-size. Both the "-40 % throughput" and the "-59 % latency" headlines are artefacts of those two choices.
6. **The genuinely unmeasured scenario is S4 (zero-copy).** Every existing GStreamer script in the repo converts to RGB and pipes to the host, i.e. it only ever measured S4(b).
7. **Settled by research:** NVDEC engine count/codecs/limits; which tools can keep frames on the GPU; version compatibility; tracker choice; low-latency flag semantics; nvstreammux batching semantics. **Still needs measurement:** absolute fps/latency/CPU on *this* 105 W AD107 at 6 streams, batching cross-over point, whether m-pose at 640 fits 150 inf/s, DeepStream-vs-custom, every KPI accuracy number.
8. **Hard constraint the brief misses: only 10 GB system RAM, ~3 GB free.** That matters more than VRAM for the CPU-decode arm.

---

## 1. NVDEC vs CPU decode — all credible published comparisons

| Source | Setup | CPU decode | NVDEC | CPU cost | Verdict |
|---|---|---|---|---|---|
| [nelux README](https://pypi.org/project/nelux/) (library author's own bench, nelux 0.11.0) | i9-13900K 24 threads + RTX 3090, Win 11, FFmpeg 8.x, output HWC uint8 | 720p 3422 / 1080p 2642 / 4K 607 fps | 720p 1651 / 1080p 667 / 4K 175 fps | CPU 874 / **1426** / 1656 % vs NVDEC 45 / **40** / 24 % | CPU ~2–4× fps; NVDEC ~9× fps per CPU-% and output stays on GPU as a `torch.Tensor` |
| [FFmpeg trac #6989](https://trac.ffmpeg.org/ticket/6989) (opened 2017) | 4K HEVC, decode-and-discard | **132 fps** | **107 fps** (-19 %); 62 fps writing to file (-37 %) | not reported | NVDEC lost — on 2017 FFmpeg, with a counter-report in the same ticket of **219 fps nvdec vs 82 fps CPU on a GTX 1080** |
| [NVIDIA forum 299051](https://forums.developer.nvidia.com/t/debugging-slow-nvdec-h264-decoding-using-ffmpeg-time-is-spent-in-avcodec-send-packet/299051) (Jul–Sep 2024) | FFmpeg-as-library, Linux, h264_cuvid | "slower than multicore CPU decoding" | GPU util **< 5 %**; frames alternating ~400 µs / ~17 ms; `cuvidMapVideoFrame64` ~11 ms periodically | — | Pipelining failure, not a hardware limit. Running **multiple decoder processes raised GPU utilization**; FFmpeg's own threads created timeline gaps |
| [NVIDIA FFmpeg guide §6](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/ffmpeg-with-nvidia-gpu/index.html) | NVIDIA's own statement | — | FFmpeg "slightly lower than the performance reported in the SDK documentation" (software overhead + init); but **"when hardware engines are saturated by parallel sessions, aggregate FFmpeg throughput matches closely with the theoretically expected hardware performance"** | §6.2: share the CUDA context across sessions | Single-session NVDEC via FFmpeg is overhead-bound; parallel sessions reach hardware peak |
| [DeepStream perf tables](https://archive.docs.nvidia.com/metropolis/deepstream-nvaie31/dev-guide/text/DS_Performance.html) | T4, ResNet10 480×272 INT8 + IOU tracker + 3 classifiers, no display | — | **43 × 1080p30 H.264** streams (78 for H.265) | **1.93 % CPU** / 23.4 % GPU. A2: 49 streams at 1.16 % CPU | The clearest published evidence that a fully-GPU pipeline frees the CPU |
| [FFmpeg codecs doc](https://ffmpeg.org/ffmpeg-codecs.html) | `thread_type` | frame threading "will increase decoding delay by **one frame per thread**" | — | — | CPU decode's fps is bought with latency *and* cores |

**Resolution of §3.** The conditions under which each wins:
- **CPU wins** when: cores are idle, per-frame host-side work is needed anyway, the output must land in host RAM as RGB, and resolution is low. It scales with core count and converts NV12→RGB on the CPU with libswscale fanned out across threads (that fan-out *is* nelux's entire advantage — strip it and nelux ≈ torchcodec).
- **NVDEC wins** when: CPU cores are contended (inference pre/post-processing, trackers, 6 Python processes), the frame's next consumer is already on the GPU, or latency matters (no frame-threading delay). It loses when driven one packet at a time from a single thread with a GPU→CPU copy per frame — which is exactly what the 2024 forum thread and trac #6989 measured.
- **On this machine**: 10 cores / 16 threads shared with 6 trackers + 6 rule layers + inference pre/post, and **10 GB RAM**. Raw decode fps is irrelevant at 150 fps total; CPU and RAM headroom and copy avoidance decide it.

**What this means for the benchmark:** S1 stays, but **fps alone is a non-answer** — report fps, CPU %, RSS and "where the frame landed (device/host)" as co-primary columns. Cap the sweep at 8–12 streams: 16 × 1080p25 = 400 fps is still under the Ada indicative figure, so NVDEC will not saturate; the CPU/RAM will, and that is the result. Add the host-RAM ceiling as an explicit failure mode.

---

## 2. NVDEC on Ada / RTX 4050 Laptop

From NVIDIA's [Video Encode and Decode GPU Support Matrix](https://developer.nvidia.com/video-encode-and-decode-gpu-support-matrix-new) [[2]](#s2) and the [NVDEC Application Note v13.0](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvdec-application-note/index.html) [[1]](#s1):

| Property | RTX 4050 Laptop (AD107) |
|---|---|
| NVDEC engines | **1** (1 chip × 1) |
| H.264 | 4:2:0 **8-bit only** — no 10-bit, no 4:2:2 |
| HEVC | 4:2:0 and 4:4:4 at 8/10/12-bit; **no 4:2:2** |
| AV1 / VP9 | AV1 4:2:0 8+10-bit; VP9 4:2:0 8/10/12-bit |
| Legacy | MPEG-1/2/4, VC-1, VP8 |
| Max resolution | HEVC and VP9 **8192×8192 = Y**; H.264 8192×8192 = **N** (App Note feature table, "GA10x3 and ADA GPUs" column) |
| Indicative throughput | **Ada 903 fps** @ 1920×1080 YUV 4:2:0 (Turing 771, Ampere 748, Pascal 694, Blackwell 2172), Windows 11, Video Codec SDK v13.0, at the highest video clocks `nvidia-smi` reports |
| Session cap | **No documented decode-session limit.** Multiple videos decode concurrently "subject to the hardware performance limit and available memory", with "minimal context-switch penalty" |
| Single-session ceiling | "performance with a single decoding session cannot exceed performance per NVDEC" |

**The GeForce session cap applies to encode, not decode.** The support matrix lists **12** concurrent *encode* sessions for the RTX 4050 Laptop and has **no concurrent-session column for decode at all**; the [NVENC Application Note](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvenc-application-note/index.html) caps non-qualified GPUs at 8 encode sessions per system. Nothing equivalent is documented for NVDEC.

**No RTX 4050 figure exists.** The 903 fps is a *proxy* measured on AD102-class silicon (the 12.2 edition's row is RTX 4090 = 883 fps). AD107 has the same-generation NVDEC but a much lower video clock inside a **105 W** board power envelope, so expect materially less. Do not quote 903 as this machine's capability.

**What this means for the benchmark:** S1's upper stream counts can be narrowed — decode-engine saturation is not reachable at 1080p25 within the brief's 16-stream sweep. Add two *new* S1 cells that the brief omits and that the matrix makes decisive: (a) confirm the cameras are H.264 **8-bit 4:2:0** (10-bit or 4:2:2 H.264 would fall back to CPU silently), (b) if they are H.265 4:2:2, NVDEC cannot decode them at all.

---

## 3. DeepStream vs custom (NVDEC + TensorRT + ByteTrack)

| Axis | DeepStream 9.1 | Custom |
|---|---|---|
| CUDA 13.2 / driver 595.84 | **Compatible** — requires CUDA 13.2 + driver 595.58.03 [[3]](#s3) | Compatible (driver ≥ 580 for any CUDA 13.x [[4]](#s4)) |
| Ada / GeForce laptop | Ada listed as supported [[3]](#s3), [[6]](#s6). GeForce/laptop GPUs are never mentioned either way | Fine |
| Host OS | Spec is **Ubuntu 24.04**; host is **26.04** → bare-metal install off-spec. Use `nvcr.io/nvidia/deepstream:9.1-triton-multiarch` | Native |
| GStreamer | Spec **1.24.2**; host has 1.28.2 → another reason to containerise | n/a |
| TensorRT | Pinned **10.16.0.72** | TRT 11.4 (current). Plan files are not portable → **build two engines from one ONNX** |
| Published performance | NVIDIA's own: T4 43 × 1080p30 H.264 at **1.93 % CPU**; A2 49 streams at 1.16 % CPU ([table](https://archive.docs.nvidia.com/metropolis/deepstream-nvaie31/dev-guide/text/DS_Performance.html)). Config: ResNet10 480×272 INT8, IOU tracker, 3 ResNet18 classifiers, display off — **not** a YOLO-pose workload | Repo's own 4060 run: 4 × YOLO26m TRT, ~2.0–2.2 GB VRAM, 55 % CPU ([BENCHMARK_REPORT](../benchmarks/BENCHMARK_REPORT.md)) |
| Known pain points | WSL throughput issue + no image encode + black display sinks; memory surge on repeated REST stream add/remove on Ubuntu 24 (workaround: `MALLOC_ARENA_MAX=1` etc.); XID errors and kernel stalls at **200+ streams**; Triton 5–15 % slower than nvinfer so prefer `nvinfer` [[6]](#s6) | Python GIL / per-process host overhead (the repo measured 55 % CPU for 4 streams); you write reconnect, batching and tracking yourself |
| Setup effort | Container pull + `nvinfer`/`nvtracker`/`nvdsanalytics` configs + a custom YOLO-pose output parser (pose is not a stock nvinfer network type) | Already ~80 % built in this repo |
| 6 GB VRAM | Not documented per-stream. `nvstreammux` surface pools + nvinfer batch + tracker all live in VRAM → must be measured | One shared engine; measured ~2 GB for 4 streams |

**No primary head-to-head "DeepStream vs custom TensorRT pipeline" comparison exists.** Everything published is NVIDIA measuring DeepStream against itself. The honest position: NVIDIA's own tables establish only that a fully-GPU batched pipeline costs ~2 % CPU for dozens of streams on datacentre cards with a tiny ResNet10. Nothing published lets you predict 6 × YOLO26-pose on a 105 W AD107. **S5 is the only way to know, and it is runnable.**

**Note on the README/Windows mismatch:** [`README.md`](../README.md) documents a Windows + `py -3.14` + `C:\cctv-insight\...` setup and the batching report ran on Windows with a 4060. The target is Linux on a 4050. Every hard-coded `C:\` path (`research_pose.py` defaults to `C:\cctv-insight\ai\models\yolo26m-pose.pt`) needs porting, the venv bootstrap is PowerShell-only, and **none** of the prior numbers transfer. Also §3's claim about Windows: DeepStream still has no native Windows build, but NVIDIA now documents a [WSL2 + Docker route](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_on_WSL2.html) (GeForce/Quadro in WDDM mode only) — so the brief's bullet is outdated, though irrelevant on Linux.

**What this means for the benchmark:** S5 is **not blocked** — reclassify it from "risk" to "runnable in container". Add to S5 a prerequisite step: build the pose engine twice (TRT 10.16 in-container, TRT 11.4 on host) from the same ONNX, and verify equivalent detections per frame *before* comparing fps, as the brief already requires. Add "custom YOLO-pose nvinfer parser" to the setup-effort finding — it is the single biggest DeepStream cost here.

---

## 4. Batching on GPU

**Reconciliation with the repo's existing data.** [`benchmarks/BENCHMARK_REPORT.md`](../benchmarks/BENCHMARK_REPORT.md) concluded "independent pipelines won on total FPS (122.7 vs 73.6), batching halved latency (29.3 → 12.1 ms)". Two confounds invalidate both headlines:
- **Mixed precision.** Batch-1 used `best_fp16.engine` (FP16); batch-4/8 used `best.engine` (**FP32**). A ~40 % throughput gap between FP16 and FP32 on Ada is entirely expected *without* any batching effect. The comparison does not isolate batching.
- **Latency was not latency.** It was "wall-clock time for the whole batch divided by the batch size". Real per-frame latency in a batched pipeline is at least the batch wall time, plus however long the mux waited for the batch to fill. Amortised per-frame cost going down is the *definition* of batching working; it is not a latency improvement.
- Also: a different GPU (4060 8 GB), and batch-8 was padded with duplicates for 4 real cameras.

The report's *secondary* findings are still sound and consistent with the primary docs: GPU util 77 → 88 %, **CPU 55 → 25 %**, VRAM roughly flat.

**Primary mechanics.**
- TensorRT optimization profiles set **kMIN/kOPT/kMAX** per input [[7]](#s7). Three consequences: "**each execution context must use a separate optimization profile**" when used concurrently; "the memory usage for different profiles can change dramatically based on the dimensions specified"; and "**some operations have tactics that only work for MIN=OPT=MAX**", disabled otherwise. So a dynamic 1→8 engine can be *slower* than a fixed batch-6 engine, and a wide profile costs VRAM you do not have.
- TensorRT best practices lists parallelism as "batching, CUDA graphs, and within-/cross-inference multi-streaming", with the threading rule "**one context per thread**" [[8]](#s8).
- `nvstreammux`: `batch-size` = "maximum number of frames in a batch", filled round-robin, averaging `batch-size/num-source` frames per batch "if all sources are live and their frame rates are all the same". `batched-push-timeout` is in **microseconds** and "**the timer starts when the first buffer of a new batch arrives**" — so it is a hard bound on added latency, paid only when a source is late. `live-source=true` changes timestamping to the last copied input buffer's PTS [[9]](#s9).

**When batching helps vs only adds latency.** It raises throughput only while the GPU is launch-bound or under-occupied. At 6 × 25 fps = 150 inferences/s the GPU has ~6.7 ms per frame; if a single batch-1 inference already takes most of that, batching buys kernel-launch and host-overhead amortisation (and, per the repo's own data, a large CPU saving). It only adds latency when the batch is not already full on arrival — i.e. whenever `batched-push-timeout` is doing real waiting. **Correct timeout ≈ one frame interval (40 ms at 25 fps)**, not more; with 6 synchronised cameras the batch fills in well under a frame time and the timeout never fires.

**The no-wait alternative:** N execution contexts on N CUDA streams, batch 1 each, one context per thread. No mux wait at all, but N× the context workspace in VRAM and N× the host-side overhead (the 55 % CPU the repo measured for 4 streams).

**What this means for the benchmark:** S2 and S3 must be **expanded and re-specified**, not narrowed. (a) Hold precision constant across all batch sizes — the prior run's main defect. (b) Add a fixed-shape batch-6 engine alongside the dynamic 1–8 profile engine, because of the MIN=OPT=MAX tactic note. (c) Redefine S3's latency as capture→result wall clock, p50/p95/p99 — the brief already says this; the repo's prior metric did not. (d) Add a mode (d): batch-6 with `batched-push-timeout` = 40 ms vs 5 ms, to measure the timeout's actual contribution. (e) Record VRAM per profile width.

---

## 5. Ways to use NVDEC

| Path | Frames stay on GPU as a tensor? | Low-latency controls | RTSP robustness | Status on this box |
|---|---|---|---|---|
| **FFmpeg CLI** `-hwaccel cuda -hwaccel_output_format cuda` | Inside FFmpeg, yes — NVIDIA: these flags "keep video frames in GPU memory for transcoding", and the GPU scaler means "memory transfers … are eliminated" [[10]](#s10). **But a CLI pipe to Python forces `hwdownload`** (NVIDIA's own multi-decode example does exactly that) → host copy. Zero-copy needs in-process libav* (PyAV/torchcodec/VALI) | `-fflags nobuffer`, `-flags low_delay`, `probesize`, `analyzeduration`, `-thread_type slice` | `rtsp_transport`, `rtsp_flags prefer_tcp`, `reorder_queue_size`, `buffer_size`, `timeout`, `err_detect ignore_err` | **ffmpeg not installed** (candidate 7:8.0.1-3ubuntu2). Must verify `ffmpeg -hwaccels` lists `cuda` after install |
| **`h264_cuvid` decoder** | Outputs NV12; built-in resize/crop options [[10]](#s10) | same | same | Same install. Note: the 2024 forum thread's Annex-B reformat overhead lives in this wrapper |
| **PyNvVideoCodec** | **Yes, best-in-class.** `decoded_frame.cuda()` (CUDA Array Interface) and `__dlpack__()`/`__dlpack_device__()` on decoded frames; "the resulting tensor **shares the same GPU memory with no data copying**"; the frame retains ownership until the tensor is destroyed [[11]](#s11) | `DisplayDecodeLatencyType` NATIVE / **LOW** / **ZERO** — "do not use this flag if the stream contains B-frames"; `ENDOFPICTURE` packet flag for immediate decode callback; `ThreadedDecoder` prefetch | **RTSP is not mentioned.** Inputs are file/bytes/seekable `BinaryIO`, plus a callback demuxer "useful for non-seekable network streaming" → **you supply the RTSP demuxer and the reconnect logic** | pip install; `libnvcuvid.so.595.84` present |
| **OpenCV `cudacodec`** | **Yes** — `nextFrame(GpuMat&, Stream&)`. `GpuMat` → torch needs `cudaPtr()`/CuPy wrapping (no DLPack) | `minNumDecodeSurfaces`; hardware-side `srcRoi` + `targetSz` (free ROI crop and resize in the decoder) | `VideoReaderInitParams.udpSource` (relaxes validation for UDP sources) and **`allowFrameDrop`** — "allow frames to be dropped when ingesting from a live capture source to prevent delay and eventual disconnection". No reconnect [[12]](#s12) | **Needs a source build** with `WITH_NVCUVID=ON` + Video Codec SDK. pip `opencv-python` does not have it. Budget a build or drop this arm |
| **GStreamer `nvcodec`** (`nvh264dec`/`nvh265dec`) | In-pipeline CUDA memory, yes; getting it out of `appsink` as a tensor is awkward — in practice people insert `videoconvert` and land in host RAM | `rtspsrc latency` (default **2000 ms**) | `rtspsrc protocols` default `tcp+udp-mcast+udp`, negotiated UDP-unicast → UDP-multicast → TCP; `timeout` 5,000,000 µs then retry over TCP [[13]](#s13) | **`gstreamer1.0-plugins-bad` not installed.** `libgstnvcodec.so` *is* in the Ubuntu 26.04 package, so `apt install` is enough |
| **DeepStream `nvv4l2decoder`** | Yes, NVMM buffers throughout; `cudadec-memtype` = device/pinned/**unified** (default) | **`low-latency-mode`** (for I + IPPP streams, **no B-frames**), **`drop-frame-interval`** (output every Nth frame — built-in frame skipping), `num-extra-surfaces`, `skip-frames` [[14]](#s14) | `nvurisrcbin` is the documented RTSP source bin; its reconnect properties were **not verified** here | Container only |

**Important finding about the repo's prior work.** All three existing scripts in [`model_research/gstream/`](../model_research/gstream/) (`modelengine_gst.py`, `_q.py`, `_shm.py`) and the batching report's pipeline end in `videoconvert → videoscale → RGB → fdsink`, i.e. the frame is copied back to the host and re-uploaded for inference. **The repo has never measured a zero-copy decode→inference path.** S4(a) is genuinely new work.

**What this means for the benchmark:** S1/S4 method list can be narrowed on evidence. **Drop** "FFmpeg CLI subprocess pipe" as a *candidate architecture* (it cannot keep frames on the GPU) while keeping it as the CPU baseline and as the NVDEC-fps reference. **Promote PyNvVideoCodec** to the primary zero-copy candidate (only path with a documented DLPack contract). **Make OpenCV `cudacodec` conditional** on a successful source build — if the build is not worth it, say so and drop the arm rather than silently substituting. Add an S0 prerequisite step: `apt install ffmpeg gstreamer1.0-plugins-bad`, then record `ffmpeg -hwaccels` and `gst-inspect-1.0 nvh264dec`.

---

## 6. Models for the 4 KPIs

**Pose backbone** ([Ultralytics YOLO26-pose](https://docs.ultralytics.com/tasks/pose/), 17 COCO keypoints, COCO val2017, T4 TensorRT10):

| Model | mAP pose 50-95 | T4 TRT10 ms | Params M | FLOPs B |
|---|---|---|---|---|
| yolo26n-pose | 57.2 | 1.8 | 2.9 | 7.6 |
| yolo26s-pose | 63.0 | 2.7 | 10.4 | 24.1 |
| **yolo26m-pose** | 68.8 | 5.0 | 21.5 | 73.3 |
| yolo26l-pose | 70.4 | 6.5 | 25.9 | 91.7 |
| yolo26x-pose | 71.6 | 12.2 | 57.6 | 202.3 |

Arithmetic, not a measurement: 6 × 25 fps = **150 inferences/s = 6.67 ms/frame budget**. m-pose is 5.0 ms on a **T4** — no RTX 4050 Laptop figure is published, so whether m-pose fits is exactly what S2 must answer. s-pose is the safe starting point; frame-skipping to 12.5 fps doubles the budget to 13.3 ms and makes m-pose comfortable. VRAM is not the constraint for the model (the repo measured ~2.0–2.2 GB for *four* YOLO26m TRT instances on a 4060) — one shared engine is clearly right at 6 GB.

**Input resolution for small objects.** [FPI-Det](https://arxiv.org/html/2509.09111v1) states phones "often appear as small as **20×20 pixels**" and that "extremely small or heavily occluded phones remain difficult" even at its best. Its benchmark on 22,879 images (29,279 face + 10,255 phone annotations) gives phone AP@.5 of 91.0 (YOLOv8-n) to 92.4 (YOLOv8-x) and AP@.5:.95 of 65.9–71.0 — **but it is a close-range face+phone dataset (workplace/education/transport), not pole-mounted CCTV**, so treat it as an optimistic upper bound. A 20×20 phone at 1080p shrinks to ~12×12 after letterboxing to 640 and essentially vanishes. Practical implication: a phone class at 640 full-frame is not viable; detect phones on **person crops** (which is what the brief's S7 variant (ii) proposes) or raise the input to 960/1280 for a second pass.

**Using Phone — the literature is thin and none of it is CCTV.** Primary sources found: FPI-Det (above, close range); an SSD/Faster-RCNN study reporting AP@0.5 of 98.97 % / 98.84 % on a *driver* (in-cabin) dataset, i.e. a totally different viewpoint and scale. No peer-reviewed evaluation of a **pose-rule** phone detector on surveillance footage was found. The repo already has the pose-rule implementation ([`algorithm_research/use_phone/research_pose.py`](../algorithm_research/use_phone/research_pose.py)): five gates (walk / gaze / zone / no-cross / freeze) with a `pass_ratio_45` over a 45-frame window and camera-angle profiles (frontal/oblique/side/topdown). Keep it — it is further along than anything published. **Caution:** both this rule and the rail rule hinge on **wrist** keypoints, and wrists are the least reliable joints — a drone-surveillance keypoint study reports wrist accuracy ≈ **60 %** at d = 5 px against ~85 % elbow and ~95 % shoulder.

**Hold on Rail — effectively no usable published baseline.** The one directly relevant paper, [arXiv 2103.07620](https://arxiv.org/abs/2103.07620), designs an escalator safety system that explicitly targets "losing balance, **not holding on to handrails** and carrying large items" using pose estimation — but it gives **no metrics** ("good performance and great application potential") and **v2 was withdrawn by the authors**. So this KPI has to be engineered from first principles: wrist keypoint inside a hand-drawn rail polygon + N-of-M smoothing, validated on your own labelled footage.

**Fine-tuning verdict.** Unavoidable for **Using Phone** (COCO `cell phone` at CCTV scale and oblique angle) and for **Hold on Rail** (no dataset exists). Avoidable for **People Counting** and probably **Green Lane** — both ride on COCO `person` detection plus geometry, where the pretrained model is already strong.

**What this means for the benchmark:** S7 must be **expanded** with an explicit resolution axis for the phone arm (person-crop detector vs full-frame at 640 vs 960), and **must not promise a number for Hold on Rail** beyond what your own labels support. S2's "model variants n/s/m at 640 + one higher resolution" is correctly scoped; add the person-crop second-stage cost as its own S2 row since S7 needs it. S7 is **blocked** on labelled footage and on the Green Lane definition.

---

## 7. Trackers

| Tracker | MOT17 test | Cost | ID switches under occlusion | Notes |
|---|---|---|---|---|
| **ByteTrack** | **80.3 MOTA / 77.3 IDF1 / 63.1 HOTA**, "30 FPS … on a single V100" (detector included) [[15]](#s15) | Kalman + IoU; Ultralytics calls it "minimum overhead" | Core idea *is* occlusion: associate low-score boxes against tracklets instead of discarding them | No ReID net → no extra VRAM |
| **BoT-SORT / BoT-SORT-ReID** | **80.5 MOTA / 80.2 IDF1 / 65.0 HOTA** [[16]](#s16) | Adds camera-motion compensation + a better Kalman state vector; paper makes no runtime claim. Ultralytics: `gmc_method: sparseOptFlow` by default, set `none` on a static camera "to save a few ms/frame"; `with_reid` off by default | Best IDF1 of the three → fewest ID switches | +3 IDF1 over ByteTrack for CMC you do not need on fixed CCTV |
| **DeepSORT** | — | Appearance model trained on a person-ReID dataset, nearest-neighbour matching | "**reduce the number of identity switches by 45 %**" vs SORT [[17]](#s17) | The ReID net is a second network in 6 GB — hard to justify |
| **DeepStream IOU / NvSORT / NvDeepSORT / NvDCF / MaskTracker** | **No published MOTA/IDF1/HOTA or fps.** The plugin's own comparison table is purely qualitative (GPU/CPU compute "Very Low"…"High") [[18]](#s18) | NvSORT efficient (no pixel data); NvDeepSORT runs ReID via TensorRT; NvDCF a correlation filter; MaskTracker SAM2, "requires significant GPU memory" | IOU is "the bare-minimum object tracker … a baseline only". NvDCF "can track without detections". Re-association "can be effective only when the state estimator is enabled" | Shadow tracking + `maxShadowTrackingAge` for occlusion; VPI backend libs cap at 128 streams/instance |

Ultralytics now ships BoT-SORT, ByteTrack, OC-SORT, Deep OC-SORT, FastTracker and **TrackTrack (the new default)** [[19]](#s19) — note the repo's `research_pose.py` pins `tracker: str = "bytetrack.yaml"`, which is still a valid explicit choice.

**Recommendation:** **ByteTrack** as the default (cheapest, no ReID, occlusion-aware by construction, already wired in). If counting errors trace to ID switches, step up to **BoT-SORT with `with_reid: false` and `gmc_method: none`** — you get the better Kalman state without paying for CMC on a fixed camera or a ReID network in 6 GB. Do not use NvDCF/IOU as the *accuracy* reference, since NVIDIA publishes no accuracy numbers for them; use them only as the DeepStream-side equivalent in S5.

**What this means for the benchmark:** S5's "verify both produce equivalent output" step gets harder — ByteTrack and NvDCF will not produce identical IDs, so **equivalence must be judged on detections-per-frame and counting error, not on ID agreement**. Drop DeepSORT/Norfair from the sweep (ReID cost unjustifiable at 6 GB) unless ID switches turn out to dominate S7's counting error.

---

## 8. Low-latency RTSP

**FFmpeg** (all from [ffmpeg-formats](https://ffmpeg.org/ffmpeg-formats.html), [ffmpeg-protocols](https://ffmpeg.org/ffmpeg-protocols.html), [ffmpeg-codecs](https://ffmpeg.org/ffmpeg-codecs.html)):

| Option | What the docs say | Effect |
|---|---|---|
| `-fflags nobuffer` | "Reduce the latency introduced by buffering during initial input streams analysis" | Startup latency |
| `probesize` | "size of the data to analyze to get stream information… **5000000 by default**" | Up to 5 MB read before the first frame — set to ~32–100 kB |
| `analyzeduration` | "how many microseconds are analyzed… defaults to **5,000,000 µs = 5 s**" | The single biggest startup stall; set to ~100 ms |
| `-flags low_delay` | "Force low delay" (no further detail given) | Decoder reorder buffer |
| `-thread_type slice` / `-threads 1` | frame threading "will increase decoding delay by **one frame per thread**" | **The main hidden latency in CPU decode** |
| `max_delay` | "maximum muxing or demuxing delay in microseconds"; **0 disables UDP packet reordering** | Trades loss-tolerance for latency |
| `rtsp_transport` | `udp`, `tcp` (interleaved in the RTSP control channel), `udp_multicast`, `http(s)`; "multiple lower transport protocols may be specified… tried one at a time" | — |
| `rtsp_flags prefer_tcp` | "Try TCP for RTP transport first, if TCP is available" | — |
| `reorder_queue_size`, `buffer_size`, `timeout` | packets buffered for reordering; max socket buffer; "socket TCP I/O timeout in microseconds" | — |
| `err_detect ignore_err`, `output_corrupt` | "ignore decoding errors, and continue decoding"; "output even potentially corrupted frames" | Survive packet loss instead of aborting |

**TCP vs UDP.** FFmpeg's docs are explicit about UDP: packets "may arrive out of order, or packets may get lost totally", and FFmpeg only **reorders** — there is no retransmission. A lost slice corrupts frames until the next IDR, so on a lossy link UDP trades latency for visible garbage and tracker-breaking artefacts. TCP interleaves RTP in the control channel: no loss, but head-of-line blocking means a congestion spike becomes a latency spike (and `rtspsrc`'s default 2000 ms jitter buffer then hides it as 2 s of delay). **For CCTV on a wired LAN: TCP, with a small jitter buffer.** For a lossy Wi-Fi link: UDP plus `err_detect ignore_err`, and accept the artefacts.

**GStreamer.** `rtspsrc latency` defaults to **2000 ms** — the single largest latency knob in the entire stack; set it to 50–200 ms. `protocols` defaults to `tcp+udp-mcast+udp`, negotiated UDP-unicast → UDP-multicast → TCP (order fixed, set the property to force TCP). `timeout` defaults to 5,000,000 µs before retrying over TCP. A rewritten `rtspsrc2` exists with different defaults [[13]](#s13).

**Camera-side settings.** **No B-frames** is not a preference, it is a prerequisite: `nvv4l2decoder`'s `low-latency-mode` is documented for "streams with I and IPPP frames and no B frames" [[14]](#s14), and PyNvVideoCodec says of its LOW/ZERO latency modes "do not use this flag if the stream contains B-frames" [[11]](#s11). B-frames also force reorder delay in every decoder. A short GOP (1–2 s) and CBR shorten recovery after loss and reconnect, and make buffering predictable — that part is engineering judgement, not a documented NVIDIA claim.

**What this means for the benchmark:** S6 can be **specified concretely now** instead of "apply the low-latency settings from Part A": the knob list above, with `rtspsrc latency` and `analyzeduration`/`probesize` as the two with the largest expected effect. S6 gains a hard prerequisite — **confirm the cameras' B-frame setting first**, because `low-latency-mode` and PyNvVideoCodec's LOW/ZERO modes are invalid with B-frames, which would otherwise produce a silently wrong result. Add a TCP-vs-UDP axis to S8, since that is where it actually shows up.

---

## 9. Accuracy practices for zone/line analytics

NVIDIA's [`nvdsanalytics`](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvdsanalytics.html) is the best primary reference for the *semantics*, even if you implement the rules yourself:

- **Reference point:** all analytics use the object's **bottom-centre** — `x_left + width/2, y_top + height`. Correct choice: the bottom-centre approximates the floor contact point, so a line drawn on the floor plane means what it looks like. Using the box centre instead makes the crossing frame depend on the person's height.
- **Line crossing:** `line-crossing-<label>=x1d;y1d;x2d;y2d;x1c;y1c;x2c;y2c` — the first pair of points is a **direction vector**, the second pair is the line. An object counts only if it both follows that direction and crosses. `extended=0` restricts counting to the configured segment (otherwise the line extends across the frame). `mode` = `strict` | `balanced` | `loose` sets how closely motion must match the direction; `loose` "checks only for a crossing with a high direction tolerance".
- **ROI:** `roi-<label>` polygon with more than three points in sequence; `inverse-roi` flips the test. `config-width`/`config-height` record the resolution the rules were drawn at so they rescale to the runtime stream — do the same in your own rule layer, or zones silently break when you change input size.
- **Direction detection needs tracker IDs** — it relies on position history.
- **There is no hysteresis in the plugin.** The doc has nothing on debouncing or smoothing; stability "depends on the upstream tracker's IDs and history". So this is work you must do yourself:

Recommended rule layer (engineering practice, flagged as such — not a documented NVIDIA recipe):
1. **Signed-side state per track** with a **dead band** around the line: a crossing fires only when the bottom-centre's signed distance changes sign *and* exceeds ±d px, which kills the jitter-induced double counts that a bare sign test produces.
2. **Minimum track age** before a track may count — DeepStream's sample configs use `probationAge: 5` for the same purpose, and its tracker holds unconfirmed targets in a "Tentative phase" before activation.
3. **Occlusion:** prefer re-association over a new ID (DeepStream's analogue is shadow tracking with `maxShadowTrackingAge`, where shadow-tracked targets are not reported downstream unless `outputShadowTracks: 1`). A new ID after an occlusion is a double count; this is the dominant counting-error mode.
4. **N-of-last-M smoothing for state KPIs** (Using Phone, Hold on Rail, Green Lane occupancy): these are durations, not events, so require the condition in N of the last M frames. The repo already does this with `pass_ratio_45` over a 45-frame window in `research_pose.py`. Report precision/recall **as a function of N/M** — it is the cheapest accuracy knob you have and the only one that costs no compute.
5. **Do not smooth crossing events.** Smoothing an event delays it by M/2 frames; smoothing a state does not.

**What this means for the benchmark:** S7 should report each KPI's precision/recall at **two or three (N,M) settings**, not one, since the brief already asks for "the effect of temporal smoothing" — that makes it a sweep, not a single number. Draw all zones/lines at a recorded reference resolution and store it with the config, so S7 results survive the S2 resolution sweep.

---

## 10. Environment detected (fills several brief [FILL IN]s, and corrects two facts)

| Item | Brief says | Actually measured on the machine |
|---|---|---|
| OS | `[FILL IN]` | **Ubuntu 26.04 LTS** ("Resolute Raccoon"), kernel 7.0.0-30-generic |
| CPU | `[FILL IN]` | **Intel Core i5-13450HX**, 10 cores / **16 threads** |
| RAM | `[FILL IN]` | **10 GB total, ~3 GB available** at snapshot — *a first-order constraint* |
| GPU power limit | "61 W" | `nvidia-smi` reports **105 W** cap (`10W / 105W`); `power.limit` query returns N/A. **Correct the brief** |
| VRAM | 6 GB | 6141 MiB, 12 MiB used idle |
| Driver / CUDA | 595.84 / 13.2 | Confirmed. `libnvcuvid.so.595.84` present → NVDEC usable |
| CUDA toolkit | — | **`nvcc` absent** |
| TensorRT / PyTorch | — | **Neither installed** |
| FFmpeg | — | **Not installed** (candidate `7:8.0.1-3ubuntu2`) |
| GStreamer | — | core **1.28.2** present; **`gstreamer1.0-plugins-bad` NOT installed** → no `nvh264dec`. `libgstnvcodec.so` is in the Ubuntu 26.04 package |
| DeepStream | — | **Not installed**; `/opt/nvidia` absent. `docker` + `nvidia-ctk` + `nvidia-container-toolkit` **are** installed |
| Disk | — | 169 GB free |

---

## 11. Verification of the brief's §3 evidence

| Claim in §3 | Primary source | Verdict | What the source actually says |
|---|---|---|---|
| NVDEC App Note (SDK 12.2) lists GTX 1060 696 / RTX 3090 742 / RTX 4090 883 fps H.264; single session cannot exceed one engine; GeForce has a single NVDEC; no CPU comparison; no 4050 | [NVDEC App Note 13.0](https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvdec-application-note/index.html), [12.2](https://docs.nvidia.com/video-technologies/video-codec-sdk/12.2/nvdec-application-note/index.html), [support matrix](https://developer.nvidia.com/video-encode-and-decode-gpu-support-matrix-new) | **Confirmed, with an update** | The 883 figure is the 12.2 edition's Ada/RTX4090 row (Windows 11, driver 551.76, 1920×1080 YUV 4:2:0). The **current 13.0 edition lists Ada at 903** (Pascal 694, Turing 771, Ampere 748, Blackwell 2172) and states the figures are **per NVDEC engine**. "Performance with a single decoding session cannot exceed performance per NVDEC" is verbatim. AD107 = 1 NVDEC confirmed. No CPU comparison and no 4050 row — confirmed. **Use 903 (13.0), not 883, and label it an AD102-class proxy.** |
| NeLux PyPI: FFmpeg CPU decode to RGB can exceed FFmpeg+NVDEC on a strong desktop CPU; resolution labels were mangled | [pypi.org/project/nelux](https://pypi.org/project/nelux/) | **Confirmed and clarified** | Labels are 720p / 1080p / 4K. i9-13900K (24 logical cores) + RTX 3090, Win 11, FFmpeg 8.x, nelux 0.11.0, HWC uint8 output. CPU: 3422 / 2642 / 607 fps at **874 / 1426 / 1656 % CPU**. NVDEC: 1651 / 667 / 175 fps at **45 / 40 / 24 % CPU**, output staying on GPU as a `torch.Tensor` via a fused NV12→RGB CUDA kernel. Also `ffmpeg-rgb24` subprocess: 2273 / 1102 / 254. The README itself notes the CPU win "is entirely the convert worker pool". **So yes, CPU beats NVDEC on fps — at ~35× the CPU cost.** Caveat: this is the library author's own benchmark on one machine (first-party for nelux, secondary for the general claim). |
| FFmpeg trac #6989, ~6 years old, root cause an FFmpeg bug: 4K HEVC 132 fps CPU vs 107 fps NVDEC | [trac.ffmpeg.org/ticket/6989](https://trac.ffmpeg.org/ticket/6989) (direct fetch blocked by bot protection; verified via search index + [ffmpeg-trac mailing list archive](https://ffmpeg.org/pipermail/ffmpeg-trac/2018-January/043040.html)) | **Partly confirmed — and materially mischaracterised** | Numbers confirmed: 132 fps CPU, **107 fps CUDA (-19 %)**, 62 fps writing to file (-37 %). But: (a) opened **2017, i.e. ~8 years old**, not 6; (b) the ticket's actual subject is *"Hwaccel cuvid fails with Error creating a NVDEC decoder: 1"* — the speed figures are a side discussion; (c) it was **closed as invalid in Jan 2018**, later reopened, and a 2020 comment notes the cuvid hwaccel was removed from FFmpeg — so "root cause was an FFmpeg bug" is not established; (d) **a counter-report in the same ticket measured 219 fps with nvdec vs 82 fps without on a GTX 1080**; (e) maintainer philipl said you would normally expect nvdec to be faster "even after accounting for read-back penalty", and another commenter made the CPU-offload point directly. **Do not cite this as evidence that NVDEC is slow.** |
| NVIDIA forum threads: NVDEC slower than multicore CPU with very low GPU utilization (packets one at a time, poor pipelining) and GPU→CPU copy slowdowns | [forum 299051](https://forums.developer.nvidia.com/t/debugging-slow-nvdec-h264-decoding-using-ffmpeg-time-is-spent-in-avcodec-send-packet/299051), [222424](https://forums.developer.nvidia.com/t/nvdec-is-working-too-slowly/222424), [115231](https://forums.developer.nvidia.com/t/nvdec-post-decode-performance-issue/115231) | **Confirmed** | 299051 (Jul–Sep 2024): "slower than multicore CPU decoding", GPU utilization "under 5 %", most of `avcodec_send_packet()` showing no GPU activity, frames alternating ~400 µs / ~17 ms, `cuvidMapVideoFrame64` ~11 ms periodically; FFmpeg's own threads alongside CUDA "causing gaps in the timeline"; **running multiple decoder processes raised overall GPU utilization**. 115231: display and colour-conversion drove most of the CPU load. No NVIDIA staff reply confirms a root cause in 299051. These are user reports — treat as evidence about *pipelining quality*, not about NVDEC's ceiling. |
| DeepStream does not support native Windows; Docker-in-WSL2 is the documented route | [DeepStream On WSL](https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_on_WSL2.html), [DS 9.1 release notes](https://docs.nvidia.com/metropolis/deepstream/9.1/text/DS_Release_notes.html) | **Confirmed (no native Windows), but the WSL route has documented caveats** | Official guide covers `nvcr.io/nvidia/deepstream:9.1-triton-multiarch` under WSL2 on Win 11, **GeForce/Quadro in WDDM mode only**, no Linux display driver inside WSL. Release notes list: "a known throughput issue while running multiple decode instances in WSL", image encode unsupported in WSL, display sinks showing black screens (use `filesink`). Irrelevant on this Linux host, as the brief says. |

---

## 12. Version compatibility matrix

Driver **595.84**, CUDA **13.2**, RTX 4050 Laptop (Ada, SM 8.9), Ubuntu **26.04**, GStreamer **1.28.2**.

| Component | Requirement (official) | Against this machine | Verdict |
|---|---|---|---|
| CUDA 13.x apps on this driver | Minor-version compatibility needs **driver ≥ 580**; CUDA 13.2 ↔ driver branch **R595** [[4]](#s4) | 595.84 is R595 | **OK.** Anything built with CUDA 13.0–13.4 runs |
| TensorRT 11.4.0 (current) | Built with **CUDA Toolkit 13.4**, "compatible with CUDA 13.x versions only"; **SM ≥ 7.5**; Ubuntu 26.04 is a listed platform [[5]](#s5) | Ada = SM 8.9; driver ≥ 580 satisfied | **OK.** Note: the Debian/RPM/tar packages require CUDA 13.x; the `tensorrt-cu12` pip wheels are the CUDA 12 track — **do not mix** |
| DeepStream 9.1 — CUDA | **CUDA 13.2** [[3]](#s3) | CUDA 13.2 | **OK — this is the headline. DeepStream is not blocked by CUDA 13.x.** |
| DeepStream 9.1 — driver | **595.58.03** [[3]](#s3) | 595.84 | **OK** |
| DeepStream 9.1 — TensorRT | **10.16.0.72** [[3]](#s3) | n/a (none installed) | **Constraint, not a blocker.** TRT plan files are version-locked → S5 needs two engines from one ONNX |
| DeepStream 9.1 — OS | **Ubuntu 24.04** [[3]](#s3) | Ubuntu **26.04** | **Blocker for bare-metal install → use the NGC container.** `docker` + `nvidia-container-toolkit` already present |
| DeepStream 9.1 — GStreamer | **1.24.2** [[3]](#s3) | **1.28.2** | Same blocker, same fix (container ships its own) |
| DeepStream 9.1 — GPU arch | Turing, Ampere, Hopper, **Ada**, Blackwell [[3]](#s3), [[6]](#s6) | Ada | **OK.** GeForce/laptop parts are never mentioned either way — an unverified gap |
| GStreamer `nvcodec` | `libgstnvcodec.so` ships in Ubuntu 26.04 `gstreamer1.0-plugins-bad` [[20]](#s20) | **not installed** | `apt install` |
| FFmpeg NVDEC | needs a build with `cuda` hwaccel | **ffmpeg not installed** | Install, then **verify `ffmpeg -hwaccels` lists `cuda`** — do not assume |
| OpenCV `cudacodec` | `WITH_NVCUVID=ON` + Video Codec SDK [[12]](#s12) | pip wheels lack it | **Source build required** — budget it or drop the arm |

**No blocker to the plan.** The only hard incompatibility is the Ubuntu 26.04 / GStreamer 1.28 host vs DeepStream 9.1's spec, and the container resolves it.

---

## 13. Open questions and [FILL IN] items still owed by the owner

1. **Green Lane: exact definition and violation rule.** Still entirely unspecified, and it determines whether this is a zone-occupancy rule, a direction rule, or a keep-clear rule — i.e. whether it costs nothing (geometry on existing tracks) or needs a new model. **S7 cannot be designed without it.**
2. **Camera stream parameters:** codec, resolution, fps, bitrate, CBR/VBR — and specifically **H.264 bit depth and chroma** (NVDEC on AD107 does H.264 8-bit 4:2:0 only) and **whether B-frames are enabled** (invalidates every low-latency mode).
3. **GOP length** — governs reconnect and post-loss recovery time.
4. **Output latency requirement:** periodic statistics (seconds OK) vs real-time alerts. This single answer decides whether batching and frame-skipping are free or forbidden, and whether S3/S6 matter at all.
5. **Labelled footage path.** S7 is wholly blocked without it. Specify per KPI: how many events, who labelled, what counts as a positive (e.g. is "phone in hand, not at ear" a positive?).
6. **Camera placement** (height, angle, distance). Decides whether phones are ever more than ~20 px and whether wrist keypoints are visible at all — `research_pose.py`'s `PROFILES` (frontal/oblique/side/topdown) must be set per camera.
7. **Can the RAM be increased?** 10 GB total with ~3 GB free is the tightest resource on the box. Recommend answering before S1, since it bounds the CPU-decode arm.
8. **Will the benchmark run headless?** The laptop display driving the same GPU consumes VRAM and GPU time.
9. **Unverified:** `nvurisrcbin`'s RTSP reconnect properties; whether Ubuntu's `ffmpeg` package is built with the `cuda` hwaccel; whether DeepStream 9.1 has any GeForce-specific limitation (never mentioned in the docs either way); the exact H.264 max decode resolution on Ada (only "8192×8192 = N" is documented).

---

## 14. Recommended revision to the benchmark plan (§6.3)

| Scenario | Revision | Why |
|---|---|---|
| **S0 (new)** | Prereq + environment phase: `apt install ffmpeg gstreamer1.0-plugins-bad`; record `ffmpeg -hwaccels`, `gst-inspect-1.0 nvh264dec`, `nvidia-smi dmon` idle baseline, free RAM; probe a real camera stream for codec/bit-depth/B-frames/GOP | Four of the five tools in S1 are **not installed**; two S1 methods are unverified as even available; B-frames silently invalidate S6 |
| **S1** | Keep all methods, but: report fps **and** CPU % **and** RSS **and** "frame landed device/host" per method. Cap the sweep at **8–12** streams. Demote FFmpeg-CLI-pipe to "CPU baseline / NVDEC fps reference" rather than a candidate architecture. Make OpenCV `cudacodec` conditional on a source build | NVDEC cannot saturate at 1080p25 within 16 streams (§2), so fps alone answers nothing; a CLI pipe cannot keep frames on the GPU (§5) |
| **S2** | **Hold precision constant across all batch sizes** (the prior run did not). Add a **fixed-shape batch-6** engine next to a dynamic 1–8 profile engine. Record VRAM per profile width. Add a person-crop phone-detector row | FP16-vs-FP32 confound invalidated the repo's prior batching verdict (§4); MIN=OPT=MAX tactic note (§4); S7 needs the crop-detector cost (§6) |
| **S3** | Redefine latency as **capture→result wall clock p50/p95/p99** (never batch-time ÷ batch-size). Add mode (d): batch-6 at `batched-push-timeout` 40 ms vs 5 ms | The prior report's latency metric measured amortised cost, not latency (§4); the timeout's cost is bounded by one frame interval (§4) |
| **S4** | **Promote to high priority — the repo has never measured it.** Primary zero-copy candidate: **PyNvVideoCodec** (DLPack/CAI contract). Secondary: OpenCV `cudacodec` (GpuMat → `cudaPtr()`), DeepStream NVMM | Every existing `gstream/` script converts to host RGB (§5); S4(b) is all that has ever been measured |
| **S5** | **Not blocked — reclassify as runnable.** Run DeepStream 9.1 in `nvcr.io/nvidia/deepstream:9.1-triton-multiarch`. Add a prerequisite: build the pose engine twice from one ONNX (TRT 10.16 in-container, 11.4 on host). Judge equivalence on **detections/frame and counting error, not ID agreement**. Add "custom YOLO-pose nvinfer parser" to the effort finding | CUDA 13.2 is DeepStream 9.1's *required* version (§12); Ubuntu 26.04 only blocks bare metal; ByteTrack and NvDCF will never agree on IDs (§7) |
| **S6** | Specify the knob list concretely: `rtspsrc latency` 2000→100 ms, `analyzeduration` 5 s→100 ms, `probesize` 5 MB→64 kB, `-fflags nobuffer`, `-flags low_delay`, `-thread_type slice`, `nvv4l2decoder low-latency-mode`, PyNvVideoCodec LOW/ZERO. **Gate on the B-frame answer** | Two biggest wins are the rtspsrc jitter buffer and FFmpeg's 5 s analyzeduration (§8); low-latency modes are documented as invalid with B-frames (§8) |
| **S7** | **Expand**: phone arm needs a resolution axis (person-crop vs 640 vs 960); every KPI reported at 2–3 (N,M) smoothing settings. **Blocked** on labelled footage + Green Lane definition. State up front that Hold on Rail has **no published baseline** to compare against | Phones are as small as 20×20 px (§6); the one relevant handrail paper was withdrawn (§6); the brief already asks for the smoothing effect (§9) |
| **S8** | Keep optional; add an explicit **TCP vs UDP** axis with `err_detect ignore_err` | Loss behaviour differs qualitatively, and only shows up on a real network (§8) |

Also: add **host RAM** to §6.2's metric list (10 GB total is a plausible failure mode for the CPU-decode arm) and correct the GPU power limit to **105 W** in §2 of the brief.

---

## Sources

<a id="s1"></a>[1] NVIDIA, *NVDEC Application Note*, Video Codec SDK 13.0 — https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvdec-application-note/index.html (and the 12.2 edition: https://docs.nvidia.com/video-technologies/video-codec-sdk/12.2/nvdec-application-note/index.html)
<a id="s2"></a>[2] NVIDIA, *Video Encode and Decode GPU Support Matrix* — https://developer.nvidia.com/video-encode-and-decode-gpu-support-matrix-new
<a id="s3"></a>[3] NVIDIA, *DeepStream Installation* (dGPU prerequisites: Ubuntu 24.04, CUDA 13.2, driver 595.58.03, TensorRT 10.16.0.72, GStreamer 1.24.2, Turing/Ampere/Hopper/ADA/Blackwell) — https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_Installation.html
<a id="s4"></a>[4] NVIDIA, *CUDA Toolkit Release Notes* (Table 2 driver branches: CUDA 13.2 ↔ R595; Table 3 minor-version compatibility: CTK 13.x min driver ≥ 580) — https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html ; *CUDA Compatibility* — https://docs.nvidia.com/deploy/cuda-compatibility/index.html
<a id="s5"></a>[5] NVIDIA, *TensorRT Support Matrix* (11.4.0 latest; built with CUDA 13.4, CUDA-13.x only; SM ≥ 7.5; Ubuntu 26.04 listed) — https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html
<a id="s6"></a>[6] NVIDIA, *DeepStream SDK 9.1 Release Notes* — https://docs.nvidia.com/metropolis/deepstream/9.1/text/DS_Release_notes.html ; *DeepStream Quickstart* — https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_Quickstart.html ; *DeepStream On WSL* — https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_on_WSL2.html
<a id="s7"></a>[7] NVIDIA, *TensorRT — Dynamic Shapes: Core Concepts* — https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/dynamic-shapes-basics.html
<a id="s8"></a>[8] NVIDIA, *TensorRT Performance Best Practices* — https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/best-practices.html
<a id="s9"></a>[9] NVIDIA, *Gst-nvstreammux* — https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvstreammux.html
<a id="s10"></a>[10] NVIDIA, *Using FFmpeg with NVIDIA GPU Hardware Acceleration* (Video Codec SDK 13.0) — https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/ffmpeg-with-nvidia-gpu/index.html
<a id="s11"></a>[11] NVIDIA, *PyNvVideoCodec API Programming Guide — Using PyNvVideoCodec APIs* — https://docs.nvidia.com/video-technologies/pynvvideocodec/pynvc-api-prog-guide/using_pynvvideocodec_apis.html
<a id="s12"></a>[12] OpenCV, `cv::cudacodec::VideoReader` — https://docs.opencv.org/4.8.0/db/ded/classcv_1_1cudacodec_1_1VideoReader.html ; header (`ColorFormat`, `VideoReaderInitParams.udpSource/allowFrameDrop/srcRoi/targetSz/rawMode`) — https://github.com/opencv/opencv_contrib/blob/4.x/modules/cudacodec/include/opencv2/cudacodec.hpp
<a id="s13"></a>[13] GStreamer, `rtspsrc` — https://gstreamer.freedesktop.org/documentation/rtsp/rtspsrc.html ; `rtspsrc2` — https://gstreamer.freedesktop.org/documentation/rsrtsp/index.html
<a id="s14"></a>[14] NVIDIA, *Gst-nvvideo4linux2* (`nvv4l2decoder`) — https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvvideo4linux2.html
<a id="s15"></a>[15] Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, arXiv:2110.06864 — https://arxiv.org/abs/2110.06864
<a id="s16"></a>[16] Aharon et al., *BoT-SORT: Robust Associations Multi-Pedestrian Tracking*, arXiv:2206.14651 — https://arxiv.org/abs/2206.14651
<a id="s17"></a>[17] Wojke et al., *Simple Online and Realtime Tracking with a Deep Association Metric*, arXiv:1703.07402 — https://arxiv.org/abs/1703.07402
<a id="s18"></a>[18] NVIDIA, *Gst-nvtracker* — https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvtracker.html
<a id="s19"></a>[19] Ultralytics, *Track mode* — https://docs.ultralytics.com/modes/track/ ; *Pose task* (YOLO26-pose table) — https://docs.ultralytics.com/tasks/pose/
<a id="s20"></a>[20] Ubuntu, `gstreamer1.0-plugins-bad` file list (resolute/amd64) — https://packages.ubuntu.com/resolute/amd64/gstreamer1.0-plugins-bad/filelist
[21] NVIDIA, *Gst-nvdsanalytics* — https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvdsanalytics.html
[22] NVIDIA, *DeepStream Performance* (dGPU stream-count tables) — https://archive.docs.nvidia.com/metropolis/deepstream-nvaie31/dev-guide/text/DS_Performance.html ; https://archive.docs.nvidia.com/metropolis/deepstream/7.0/dev-guide/text/DS_Performance.html
[23] FFmpeg, *Formats Documentation* (`fflags nobuffer`, `probesize`, `analyzeduration`, `max_delay`) — https://ffmpeg.org/ffmpeg-formats.html ; *Protocols* (RTSP options) — https://ffmpeg.org/ffmpeg-protocols.html ; *Codecs* (`flags low_delay`, `thread_type`, `err_detect`) — https://ffmpeg.org/ffmpeg-codecs.html
[24] NeLux, PyPI README (decode benchmarks; **first-party for nelux, secondary for the general CPU-vs-NVDEC claim**) — https://pypi.org/project/nelux/
[25] FFmpeg Trac #6989 — https://trac.ffmpeg.org/ticket/6989 (direct fetch blocked by bot protection; content cross-checked against the ffmpeg-trac mailing-list archive: https://ffmpeg.org/pipermail/ffmpeg-trac/2018-January/043040.html)
[26] NVIDIA Developer Forums (**user reports, not NVIDIA statements**): https://forums.developer.nvidia.com/t/debugging-slow-nvdec-h264-decoding-using-ffmpeg-time-is-spent-in-avcodec-send-packet/299051 ; https://forums.developer.nvidia.com/t/nvdec-is-working-too-slowly/222424 ; https://forums.developer.nvidia.com/t/nvdec-post-decode-performance-issue/115231
[27] NVIDIA, *NVENC Application Note* (encode session limits — cited only to show the cap is encode-side) — https://docs.nvidia.com/video-technologies/video-codec-sdk/13.0/nvenc-application-note/index.html
[28] Zhang et al., *FPI-Det: A Face–Phone Interaction Dataset for Phone-Use Detection and Understanding*, arXiv:2509.09111 — https://arxiv.org/html/2509.09111v1
[29] *Potential Escalator-related Injury Identification and Prevention Based on Multi-module Integrated System for Public Health*, arXiv:2103.07620 — https://arxiv.org/abs/2103.07620 — **v2 withdrawn by the authors; no metrics reported**
[30] Singh et al., *Eye in the Sky: Real-time Drone Surveillance System for Violent Individuals Identification*, arXiv:1806.00746 — https://arxiv.org/pdf/1806.00746 (per-joint keypoint accuracy: wrist ≈ 60 %, elbow ≈ 85 %, shoulder ≈ 95 % at d = 5 px)
[31] *Detecting Usage of Mobile Phones using Deep Learning Technique* (SSD/Faster-RCNN AP@0.5 98.97 % / 98.84 % on a **driver** dataset) — https://www.researchgate.net/publication/343290099_Detecting_Usage_of_Mobile_Phones_using_Deep_Learning_Technique — **secondary host; in-cabin viewpoint, not CCTV. Weak evidence for this project.**
[32] This repo: [`README.md`](../README.md), [`benchmarks/BENCHMARK_REPORT.md`](../benchmarks/BENCHMARK_REPORT.md), [`algorithm_research/use_phone/research_pose.py`](../algorithm_research/use_phone/research_pose.py), [`model_research/gstream/`](../model_research/gstream/)

**Explicitly unverified / could not verify:** `nvurisrcbin` RTSP reconnect properties; whether Ubuntu's `ffmpeg` binary carries the `cuda` hwaccel; any DeepStream GeForce-specific limitation; the exact H.264 maximum decode resolution on Ada; any published MOTA/IDF1/HOTA figure for DeepStream's NvDCF/NvSORT/IOU trackers (NVIDIA publishes only qualitative ratings); any published head-to-head DeepStream-vs-custom-TensorRT-pipeline comparison; any NVDEC throughput figure specific to the RTX 4050 Laptop.
