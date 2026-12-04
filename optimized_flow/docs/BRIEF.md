Research & Benchmark Brief: Multi-Camera CCTV Analytics on a Laptop GPU

Give this whole document to the research agent as its task. Items marked [FILL IN] are unknown and must be filled in by the owner (or detected by the agent and confirmed with the owner).

1. Goal

Decide the best way to run a 6-camera RTSP CCTV analytics pipeline on a single laptop GPU, delivering 4 KPIs, using measured evidence rather than assumptions.

The four KPIs:

People Counting: count people crossing a line or entering a zone.
Green Lane: [FILL IN: exact definition and violation rule, e.g. lane that must be kept clear / must be used / direction of travel]
Using Phone: detect a person using a mobile phone.
Hold on Rail: detect a person holding a handrail (assumed: escalator/stairs handrail; [FILL IN: confirm]).

The research must answer:

Which decode path is best: CPU decode vs NVDEC, via which tool?
Does batching help here, and what does it cost in latency?
Custom pipeline (NVDEC + TensorRT + open-source tracker) vs DeepStream: which is better for 6 cameras on this machine?
Which models and rules reach acceptable accuracy for each KPI, and at what compute cost?
How many cameras can this machine handle in real time, and where is the bottleneck?
2. Environment (known facts)
Item	Value
GPU	NVIDIA GeForce RTX 4050 Laptop, 6 GB VRAM, 61 W power limit (Ada Lovelace)
Driver / CUDA	595.84 / CUDA 13.2
OS	Linux native (Ubuntu or similar; [FILL IN: lsb_release -a])
CPU / RAM	[FILL IN: CPU model, core count, RAM]
Cameras	6 × RTSP, [FILL IN: codec (H.264/H.265), resolution, fps, bitrate]
Camera placement	[FILL IN: location, mounting height, angle, distance to subjects]
Output need	[FILL IN: periodic statistics/reports (latency of seconds is fine) OR real-time alerts (low latency matters)]
Sample footage	[FILL IN: path to recordings from the real cameras, ideally with manual labels]

Laptop caveats the agent must handle: use AC power and a performance power mode, log GPU clocks, temperature and power throughout (nvidia-smi dmon -s pucm or equivalent), and flag any thermal or power throttling in results. Compatibility of the installed driver/CUDA 13.2 with TensorRT and DeepStream versions must be verified, not assumed.

3. Evidence already gathered (verify, do not blindly trust)

These came from a quick web search. Re-check each against the primary source and extend them.

NVIDIA NVDEC Application Note (Video Codec SDK 12.2) lists indicative H.264 decode throughput per NVDEC engine: GTX 1060 696 fps, RTX 3090 742 fps, RTX 4090 883 fps (Windows 11, driver 551.76). A single decode session cannot exceed one engine's throughput, and GeForce GPUs have a single NVDEC. It does not compare against CPU decode and does not list the RTX 4050.
NeLux (PyPI README) reports one hardware data point (i9-13900K 24 threads + RTX 3090, Windows 11, FFmpeg 8.x). The extracted figures suggest FFmpeg CPU decode to RGB can exceed FFmpeg + NVDEC on a strong desktop CPU, but resolution labels were lost in extraction and outputs differ. Treat as unverified; re-read the original page.
FFmpeg Trac ticket #6989 (about 6 years old, root cause was an FFmpeg bug): 4K HEVC decoded at 132 fps on CPU vs 107 fps with NVDEC.
NVIDIA forum threads report NVDEC slower than multicore CPU decode with very low GPU utilization (packets sent one at a time, poor pipelining) and slowdowns caused by GPU→CPU frame copies.
DeepStream does not support native Windows; it runs on Linux, and NVIDIA documents a Docker-in-WSL2 route for Windows 11. Not relevant here since the OS is Linux, but note it in the report.

Working position (to be tested, not assumed): NVDEC's likely advantages are freeing CPU cores and avoiding GPU↔CPU copies, not raw decode speed. For 6 × 25 fps (150 fps total) raw throughput is probably not the bottleneck; CPU headroom and latency are. The benchmark must confirm or refute this on this machine.

4. Target pipeline (architecture to evaluate)
6 × RTSP cameras
   → decode (CPU libavcodec  vs  NVDEC)
   → GPU preprocessing (colour convert NV12→RGB, letterbox resize, normalise, CHW)
   → YOLO-pose via TensorRT (FP16; INT8 if calibration is feasible)
        outputs: person boxes + body keypoints
   → tracker (ByteTrack / BoT-SORT; or NvDCF if DeepStream)
   → KPI rule layer
        People Counting : tracked ID crosses a line / enters a zone
        Green Lane      : tracked position/direction vs lane polygon
        Hold on Rail    : wrist keypoints inside rail polygon
        Using Phone     : pose rule (hand near ear/face, head tilt) and/or phone detector on person crops
   → temporal smoothing (e.g. condition true in N of last M frames)
   → store results (database / report / alerts)

Design points to evaluate: one shared model instance serving all 6 streams (VRAM is only 6 GB); one pipeline per camera with batch size 1 and multiple CUDA streams vs batched inference; frame skipping (analysing every 2nd or 3rd frame); a "latest frame wins" policy that drops stale frames.

5. Part A: Research (do first)

Use primary sources (official docs, repos, papers). Cite a link for every claim. Deliver a table plus sources, at most 3 pages.

NVDEC vs CPU decode: all credible published comparisons; under which conditions each wins (CPU strength, codec, resolution, pipelining, output location). Resolve the conflicting evidence in section 3.
NVDEC on the RTX 4050 laptop (Ada): number of NVDEC engines, supported codecs and limits, any per-session or concurrency limits.
Ways to use NVDEC: FFmpeg (-hwaccel cuda -hwaccel_output_format cuda, h264_cuvid), PyNvVideoCodec, OpenCV cudacodec, GStreamer (nvv4l2decoder), DeepStream. For each: zero-copy to GPU tensors, low-latency options, RTSP robustness (reconnects, packet loss).
Low-latency RTSP settings for FFmpeg and GStreamer (rtspsrc latency, -fflags nobuffer, -flags low_delay, probe size), TCP vs UDP trade-offs, camera-side settings (B-frames, GOP).
Batching on GPU: when it raises throughput, when it only adds latency, TensorRT dynamic batch/optimization profiles, nvstreammux batch-size and batched-push-timeout, concurrent execution contexts and CUDA streams as the no-wait alternative.
Models for the KPIs: YOLO-pose variants and sizes suitable for 6 GB, input resolution needed for small objects like phones; evidence on phone-use detection from CCTV (pose-based rules vs dedicated detector vs action classifier) and on handrail-holding detection; need for fine-tuning.
Trackers: ByteTrack, BoT-SORT, DeepSORT/Norfair vs NvDCF/IOU in DeepStream: accuracy, cost, ID-switch behaviour.
Custom pipeline vs DeepStream on a single mid-range GPU with 6 streams: published comparisons, practical pain points, version compatibility with driver 595.84 / CUDA 13.2.
Accuracy-oriented practices for zone/line analytics (line-crossing logic, hysteresis, handling occlusion) and for temporal smoothing.
6. Part B: Benchmarks
6.1 Rules for fair, reproducible results
Use the same video files for all methods (looped local files). Prepare variants for each codec/resolution under test.
Identical model, weights, input size and thresholds across methods.
Warm-up 10 s or 200 frames, discarded. Measure at least 60 s per run. At least 5 repeats; report mean, standard deviation, min and max.
Close other GPU users; AC power and performance mode; log clocks, temperature and power; flag throttling.
Record every software version, command line and config.
Never invent numbers. If something cannot be run, write "not run" and why. Do not silently substitute another method.
Start with a smoke test (1 stream, 60 s) before scaling up.
6.2 Metrics
Metric	How
Throughput (total and per-stream FPS)	frames completed per second
End-to-end latency p50/p95/p99	timestamp at frame capture vs result emitted
CPU usage (total and per process)	psutil / pidstat; this is a primary metric for the decode comparison
GPU utilisation, NVDEC utilisation, VRAM	nvidia-smi dmon, nvidia-smi --query-gpu
Power and temperature, clocks	nvidia-smi, to detect throttling
Dropped/stale frames	frames in vs frames processed
Max real-time streams	highest stream count where every stream keeps ≥ source fps with no drops
KPI accuracy	precision, recall, F1 per KPI on labelled footage; counting error (MAE / % error) for People Counting
6.3 Scenarios

S1: Decode only. Methods: FFmpeg CPU (software), FFmpeg + NVDEC, OpenCV cudacodec, PyNvVideoCodec, GStreamer/DeepStream nvv4l2decoder. Streams in parallel: 1, 2, 4, 6, 8, 12, 16 (stop at saturation). Report FPS and CPU load, not FPS alone. Goal: settle the CPU vs NVDEC question on this hardware.

S2: Inference only. PyTorch (FP32/FP16), ONNX Runtime (CUDA EP), TensorRT (FP32/FP16/INT8 if feasible). Batch sizes 1, 2, 4, 6, 8, 16. Model variants: pose model sizes (n/s/m) at input 640 and at least one higher resolution (e.g. 960 or 1280). Report time per batch, effective FPS, latency, VRAM.

S3: Batching vs no batching (full pipeline). Same pipeline at N = 1, 2, 4, 6 streams in three modes: (a) batch 1, one pipeline per camera with multiple CUDA streams and contexts; (b) batched across cameras with a very small timeout; (c) batched with a larger timeout. Compare throughput, p95/p99 latency and GPU utilisation. State clearly where batching helps and where it only adds waiting.

S4: Memory-copy cost. Custom pipeline in two variants: (a) frames stay on GPU from decode to inference; (b) frames copied to CPU and back. Report throughput, CPU load and latency differences.

S5: End-to-end, custom vs DeepStream. Custom: decode → GPU preprocessing → TensorRT → tracker (ByteTrack). DeepStream: nvurisrcbin/nvv4l2decoder → nvstreammux → nvinfer → nvtracker → sink. Streams: 1, 2, 4, 6, 8 (to saturation). Verify both produce equivalent output (boxes + track IDs, comparable detections per frame) before comparing speed. Include setup effort and version-compatibility problems as findings.

S6: Latency-tuned configuration. Apply the low-latency settings from Part A (minimal buffering, small RTSP jitter buffer, drop stale frames, async stages with queue size 1 to 2) and measure end-to-end latency for 6 cameras against the default configuration.

S7: KPI accuracy. On labelled real footage, evaluate each KPI with the chosen model and rules. Include: People Counting error vs manual count; Green Lane rule correctness; Hold on Rail with pose-in-zone; Using Phone with (i) pose rule only, (ii) phone detector on person crops, (iii) both. Report precision/recall and the effect of temporal smoothing. Record the compute cost of each variant, since the phone detector is expected to be the most expensive and least accurate.

S8 (optional): live RTSP. Repeat S5/S6 with real or simulated RTSP (e.g. MediaMTX with FFmpeg looping) to capture network jitter, reconnects and VBR bitrate effects. File-based results show capacity; RTSP results show real-world behaviour. Report both and the gap between them.

7. Deliverables
benchmark/
├── README.md              # how to run, versions, machine spec
├── env_info.txt           # nvidia-smi, CUDA/TensorRT/DeepStream/FFmpeg versions, CPU info
├── scripts/               # one script per scenario + run_all.sh
├── configs/               # nvinfer, nvtracker, KPI zone/line definitions
├── results/raw/*.csv      # raw per-run data
├── results/summary.csv    # mean/stdev/min/max
├── charts/*.png           # FPS vs streams, CPU% vs streams, latency p95, GPU/NVDEC util
└── REPORT.md

REPORT.md must contain:

Executive summary (max 10 lines) with a clear recommendation for 6 cameras on this laptop.
Answer to "is NVDEC better than CPU decode here?", supported by S1 data (FPS, CPU load, latency).
Answer to "does batching help?", with the throughput vs latency trade-off from S2/S3.
Custom pipeline vs DeepStream verdict from S5 (performance, effort, compatibility).
Maximum real-time stream count and the identified bottleneck.
Per-KPI accuracy results and which KPIs need fine-tuning or better data (especially Using Phone).
Recommended final configuration (model, precision, batching mode, decode path, latency settings).
Limitations, things not tested, and next steps.
Sources.
8. How to work
Phase 0: detect the environment, confirm the [FILL IN] items with the owner, and report anything missing.
Phase 1: Part A research; show the summary and the final benchmark plan before running large experiments.
Phase 2 to 6: run S1 → S2 → S3/S4 → S5/S6 → S7 (→ S8), reporting early results after each phase so the owner can redirect.
Save raw data for every run. If a component fails to install or is unsupported, report the problem instead of working around it silently.
End with what worked, what failed, and recommended next steps.