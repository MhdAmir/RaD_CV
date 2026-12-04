# Optimized Flow: Deteksi Orang Multi-Kamera CCTV di GPU Laptop

Riset ini mencari cara paling efisien menjalankan deteksi orang (YOLO11 + TensorRT FP16) untuk banyak kamera
CCTV 1080p sekaligus di satu laptop.

**Mesin:** RTX 4050 Laptop (6 GB, 1 NVDEC), i5-13450HX, RAM 10 GB.
**Video uji:** rekaman CCTV HEVC dan H.264 1080p, diputar ulang seperti kamera live.

## Ringkasan

| | Sebelum | Sesudah |
|---|---|---|
| 1 kamera, yolo11n | NVDEC 90 fps, CPU decode 217 fps | **NVDEC zero-copy 566 fps** (2,6× CPU decode, 6,3× NVDEC lama) |
| CPU untuk 1 kamera, yolo11n | 246% (CPU decode) | **93%** |
| 8 kamera × 25 fps, yolo11m | 175 fps, 12,8% frame terbuang | **200 fps, 0,1% terbuang, p95 23 ms** |
| 8 kamera × 25 fps, yolo11n | CPU 285%, p95 15 ms | **CPU 61%, p95 6 ms** |

1. **NVDEC sebenarnya tidak lebih lambat.** Dulu hasil decode NVDEC disalin GPU → CPU → GPU. Setelah frame dibiarkan
   tetap di GPU sampai inference selesai, NVDEC menjadi jalur tercepat dan paling hemat CPU.
2. **Batas mesin ini adalah 8 kamera 1080p × 25 fps**, bahkan untuk yolo11m. Dengan yolo11m, GPU yang penuh lebih dulu,
   bukan NVDEC.
3. **Di atas 8 kamera, yang membatasi adalah proses Python (GIL).** Saat itu GPU baru terpakai 59–75%.
4. **Batching hampir tidak membantu** di GPU ini. Untuk model kecil, batch 1 memberi latency 2–3× lebih rendah dengan fps
   yang sama.

![Sebelum vs sesudah](charts/summary_before_after.png)

---

## 1. Masalah awal: NVDEC terlihat kalah

Pada benchmark pertama, NVDEC + TensorRT hanya 59–68 fps, sedangkan CPU decode + TensorRT mencapai 95–194 fps.

![Decode x backend](charts/3_tensorrt/decode_vs_tensorrt.png)

Padahal kalau hanya decode, NVDEC menghasilkan fps 4,6–9× lebih banyak per 1% CPU yang dipakai:

![fps per CPU](charts/1_decode/fps_per_cpu_percent.png)

Penyebabnya ada di cara frame diambil. Decoder diminta menaruh hasil di RAM, lalu frame disalin lagi, dibalik
urutan warnanya di CPU, di-resize di CPU, dan baru dikirim lagi ke GPU. Decode dan inference juga berjalan bergantian di
satu thread.

```
Lama : NVDEC → RAM → salin → BGR → resize (CPU) → GPU → TensorRT → NMS → hasil
Baru : NVDEC → (tetap di GPU) → resize → TensorRT → NMS → hanya kotak deteksi ke CPU
```

## 2. Perbaikan: NVDEC zero-copy

Decoder memakai CUDA context dan stream yang sama dengan PyTorch, frame diambil lewat DLPack tanpa disalin, dan
letterbox, inference, serta NMS berjalan di GPU. Hasil deteksinya sama dengan jalur lama (599 dari 600 frame punya jumlah
deteksi yang sama, IoU kotak 0,99).

![Zero-copy fps](charts/4_zero_copy/zero_copy_fps.png)

## 3. Lima kamera bersamaan

Mode realtime (tiap video diputar sesuai fps aslinya). NVDEC zero-copy memberi latency dan CPU paling rendah untuk semua
model, sedangkan NVDEC lama membuang 24,6% frame dengan yolo11m.

![5 kamera realtime](charts/5_multi_camera/multi_stream_realtime.png)

Mode throughput (decode secepat mungkin). NVDEC zero-copy mencapai 500–569 fps (yolo11n) dengan sekitar 1,1 core CPU.
CPU decode butuh hampir 7 core untuk 311 fps.

![5 kamera throughput](charts/5_multi_camera/multi_stream_throughput.png)

## 4. Delapan kamera × 25 fps (target 200 fps)

Hanya NVDEC zero-copy yang mencapai 200 fps untuk ketiga model. Dengan yolo11m, kedua jalur CPU decode mulai membuang frame.

![8 kamera realtime](charts/5_multi_camera/multi_8cam_realtime.png)

## 5. Menambah kamera sampai pipeline jebol

Di 10 kamera ke atas frame mulai terbuang, padahal GPU baru terpakai 59–75%. Jalur CPU decode runtuh di 16 kamera
(3 fps, CPU 1006%).

![Sweep kamera](charts/5_multi_camera/multi_camera_sweep.png)

## 6. Pipeline final: `live_pipeline.py` dan `demo_live.py`

Hasil riset digabung menjadi satu pipeline: satu thread NVDEC per kamera, letterbox di GPU, antrean "frame terbaru",
TensorRT batch dinamis 1–8 atau batch 1, NMS di GPU, dan satu kali salin hasil ke CPU per batch.
`demo_live.py` menampilkan mosaik 8 kamera dan bisa berganti decoder, model, dan mode batch saat berjalan.

8 kamera × 25 fps, NVDEC zero-copy:

| Model | Batch | fps (target 200) | Frame terbuang | Latency p95 |
|---|---|---|---|---|
| yolo11n | dinamis | 200 | 0% | 20 ms |
| yolo11n | 1 | 200 | 0% | **8 ms** |
| yolo11s | dinamis | 200 | 0% | 29 ms |
| yolo11m | dinamis | 186–192 | 5–8% | 81 ms |
| yolo11m | 1 | 184–189 | 5–7% | 72 ms |

yolo11m di sini lebih rendah daripada tabel 8 kamera di atas karena clock GPU laptop sedang lebih rendah. Benchmark lama
yang diulang pada sesi yang sama juga hanya mencapai 191 fps.

## Rekomendasi

- Pakai **NVDEC zero-copy, satu thread decode per kamera, antrean frame terbaru, dan inference batch 1.**
- Sampai 8 kamera × 25 fps, yolo11m masih masuk. Untuk lebih banyak kamera, pecah ke beberapa proses, atau kurangi
  beban GPU (INT8, input lebih kecil, deteksi selang-seling dengan tracker).
- Pantau `utilization.gpu` dan `utilization.decoder`. Di mesin ini GPU akan penuh lebih dulu daripada NVDEC.

Penjelasan teknis lengkap, batasan, dan langkah berikutnya ada di [docs/KESIMPULAN.md](docs/KESIMPULAN.md).

---

## Isi folder

```
optimized_flow/
├── README.md              ringkasan hasil (file ini)
├── live_pipeline.py       pipeline final: NVDEC → TensorRT → NMS di GPU
├── demo_live.py           demo mosaik multi-kamera
├── benchmarks/            script benchmark dan pembuat grafik, berurutan 1–5
├── charts/                grafik hasil, satu folder per eksperimen
├── results/               CSV hasil, satu folder per eksperimen
├── docs/                  brief, riset literatur, info mesin, kesimpulan
├── tools/                 build engine TensorRT batch dinamis dengan RAM kecil
├── experiments/           eksperimen lain (YOLO-World)
└── models/                .pt / .onnx / .engine (tidak di-commit)
```

| Eksperimen | Script | Hasil |
|---|---|---|
| 1. Decode saja: CPU vs NVDEC | `benchmarks/decode_benchmark.py` | `results/1_decode/`, `charts/1_decode/` |
| 2. Decode + deteksi PyTorch | `benchmarks/detect_benchmark.py` | `results/2_detect/`, `charts/2_detect/` |
| 3. PyTorch vs TensorRT | `benchmarks/trt_benchmark.py` | `results/3_tensorrt/`, `charts/3_tensorrt/` |
| 4. NVDEC zero-copy, 1 kamera | `benchmarks/zero_copy_benchmark.py` | `results/4_zero_copy/`, `charts/4_zero_copy/` |
| 5. Multi-kamera (5, 8, 10–16) | `benchmarks/multi_stream_benchmark.py`, `plot_multi_stream.py` | `results/5_multi_camera/`, `charts/5_multi_camera/` |

Eksperimen 2 dan 3 masih memakai jalur NVDEC lama (frame disalin ke CPU), jadi angka NVDEC di sana bukan performa NVDEC
yang sebenarnya.

Demo: `python demo_live.py --model yolo11s` dari folder ini, dengan `.venv` aktif.
