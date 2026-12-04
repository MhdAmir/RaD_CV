# Kesimpulan Riset: NVDEC vs CPU Decode untuk Multi-Kamera CCTV

Mesin: RTX 4050 Laptop (AD107, 6 GB, 1 NVDEC), i5-13450HX (16 thread), RAM 10 GB, driver 595.84.
Software: torch 2.15 (CUDA 13.2), TensorRT 11.4, PyNvVideoCodec 2.2.4, Ultralytics 8.4.202.
Model: YOLO11 n/s/m, TensorRT FP16, input 640. Tanggal: 2026-12-03.

---

## 1. Jawaban singkat

1. **NVDEC tidak lebih berat dari CPU decode. Yang berat adalah cara kita memakainya dulu.** Benchmark lama
   memindahkan frame GPU → CPU → GPU. Begitu frame dibuat tetap di GPU (zero-copy), NVDEC menjadi
   **2,6× lebih cepat** dari CPU decode untuk 1 kamera (566 vs 217 fps, yolo11n), dengan CPU kurang dari separuhnya.
2. **Untuk banyak kamera, pilihan terbaik adalah NVDEC zero-copy dengan batch 1.** Varian ini punya
   latency terendah dan CPU paling kecil di semua model. Contohnya 8 kamera × 25 fps dengan yolo11m: 200 fps, drop 0,1%, p95 23 ms,
   CPU 118%.
3. **Batas mesin ini dengan script sekarang: 8 kamera 1080p × 25 fps** untuk yolo11n/s/m. Dengan yolo11m, 8 kamera itu
   sudah di batas GPU. Kamera yang hanya 12 fps bisa sekitar 2× lebih banyak.
4. **Di atas 8 kamera, yang membatasi adalah proses Python (GIL), bukan GPU atau NVDEC.** Saat frame mulai
   terbuang, GPU baru terpakai 59–75% dan NVDEC ≤ 34%.
5. **Batching (batch-5) hampir tidak menguntungkan** di mesin ini. Di throughput ia hanya menambah 0–14%, dan di realtime
   justru lebih buruk karena engine-nya statis (slot kosong tetap dihitung).

---

## 2. Kenapa dulu NVDEC terlihat kalah

Hasil lama di `results/3_tensorrt/trt_summary.csv`: CPU decode + engine 193 fps, NVDEC + engine **67 fps**. Penyebabnya ada di
`benchmarks/decode_benchmark.py::nvdec_decode_frames()`, yang juga dipakai oleh `detect_benchmark.py` dan `trt_benchmark.py`:

| Masalah | Akibat |
|---|---|
| `CreateDecoder(..., usedevicememory=False)` | PyNvVideoCodec langsung menyalin hasil decode ke **RAM** |
| `np.array(np.from_dlpack(fr), copy=True)` | salinan kedua di RAM (~6 MB per frame 1080p) |
| `rgb[:, :, ::-1]` (array tidak contiguous) | Ultralytics harus menyalin ulang |
| Letterbox/normalisasi di CPU, lalu upload ke GPU | frame bolak-balik GPU → CPU → GPU |
| Decode dan inference di satu thread, berurutan | tidak ada overlap. CPU tertahan tepat 100% (satu core) |

Docstring `decode_benchmark.py` menyebut jalur itu "zero-copy", padahal tidak. Hasil decode-only di
`results/1_decode/summary.csv` tetap valid, karena NVDEC memang setara dengan CPU dalam fps dan jauh lebih hemat CPU. Yang tidak valid
adalah perbandingan end-to-end di `detect_summary.csv` dan `trt_summary.csv`.

**Perbaikan (zero-copy):** `usedevicememory=True`, decoder memakai CUDA context dan stream yang sama dengan torch,
`torch.from_dlpack(fr)` tanpa copy, lalu letterbox, inference, dan NMS semuanya di GPU. Yang dikirim ke CPU hanya kotak deteksi.
**Cek kebenaran:** pada 600 frame, 599 frame punya jumlah deteksi yang sama dengan jalur lama, dengan IoU kotak 0,99.

---

## 3. Hasil

### 3.1 Satu kamera (`benchmarks/zero_copy_benchmark.py`, DEV_Gerbang_Depan_2 HEVC 1080p)

| Varian | yolo11n fps | yolo11s fps | yolo11m fps | CPU (n) |
|---|---|---|---|---|
| CPU decode + `predict()` (cara lama) | 217 | 203 | 152 | 246% |
| NVDEC lama + `predict()` | 90 | 88 | 79 | 99% |
| CPU decode + preprocess GPU | 252 | 215 | 152 | 237% |
| **NVDEC zero-copy** | **566** | **378** | **210** | **93%** |
| NVDEC zero-copy + thread decode | 585 | 390 | 212 | 115% |

Grafik: `charts/4_zero_copy/zero_copy_fps.png`, `charts/4_zero_copy/zero_copy_cpu.png`

### 3.2 Lima kamera (`benchmarks/multi_stream_benchmark.py`, campuran HEVC + H.264 1080p)

**Realtime** (tiap video diputar sesuai fps aslinya, total 99 fps):

| Varian | p95 / CPU (n) | p95 / CPU (s) | p95 / CPU (m) | Drop (m) |
|---|---|---|---|---|
| CPU decode + `predict()` | 16 ms / 185% | 11 ms / 172% | 16 ms / 175% | 0% |
| NVDEC lama | 67 ms / 120% | 83 ms / 119% | 106 ms / 122% | **24,6%** |
| CPU decode + preprocess GPU | 14 ms / 218% | 12 ms / 210% | 20 ms / 219% | 0% |
| **NVDEC zero-copy** | **6 ms / 51%** | **7 ms / 55%** | **10 ms / 61%** | 0,1% |
| CPU + preprocess GPU, batch-5 | 18 ms / 218% | 17 ms / 203% | 43 ms / 204% | 0,1% |
| NVDEC zero-copy, batch-5 | 12 ms / 64% | 17 ms / 94% | 42 ms / 157% | 0,1% |

**Throughput** (decode secepat mungkin), fps total / CPU:

| Varian | yolo11n | yolo11s | yolo11m |
|---|---|---|---|
| CPU decode + `predict()` | 227 / 483% | 209 / 451% | 162 / 367% |
| CPU decode + preprocess GPU, batch-5 | 311 / 688% | 315 / 705% | 207 / 497% |
| NVDEC zero-copy | 500 / 112% | 379 / 116% | 204 / 111% |
| **NVDEC zero-copy, batch-5** | **569 / 113%** | **392 / 118%** | 207 / 118% |

Grafik: `charts/5_multi_camera/multi_stream_realtime.png`, `charts/5_multi_camera/multi_stream_throughput.png`

### 3.3 Delapan kamera × 25 fps (target 200 fps)

| Model | CPU decode + `predict()` | CPU decode + preprocess GPU | **NVDEC zero-copy** |
|---|---|---|---|
| yolo11n | 200 fps, p95 15 ms, CPU 285% | 200 fps, p95 33 ms, CPU 522% | **200 fps, p95 6 ms, CPU 61%** |
| yolo11s | 200 fps, p95 14 ms, CPU 274% | 200 fps, p95 12 ms, CPU 300% | **200 fps, p95 3 ms, CPU 55%** |
| yolo11m | 175 fps, **drop 12,8%** | 170 fps, **drop 15,3%** | **200 fps, drop 0,1%, p95 23 ms, CPU 118%** |

Di mode throughput (8 kamera), NVDEC zero-copy mencapai 510 / 388 / 215 fps (n / s / m) dengan CPU sekitar 1,1 core.

### 3.4 Kamera ditambah melewati 8 (mode realtime, 25 fps per kamera)

| Model | Kamera | NVDEC zero-copy: fps (target) / drop / GPU | CPU decode + preprocess GPU: fps / drop |
|---|---|---|---|
| yolo11m | 10 | 163 (250) / 35% / 70% | 93 / 63% |
| yolo11m | 12 | 169 (300) / 44% / 75% | 57 / 81% |
| yolo11s | 12 | 238 (300) / 21% / 59% | 89 / 70% |
| yolo11s | 16 | 220 (400) / 45% / 60% | **3 / 99%** (runtuh, CPU 1006%) |

Grafik: `charts/5_multi_camera/multi_8cam_realtime.png`, `multi_8cam_throughput.png`, `multi_camera_sweep.png`

---

## 4. Penjelasan teknis

**Kenapa fps CPU dan NVDEC sama untuk yolo11m (sekitar 207 fps)?**
Throughput pipeline mengikuti tahap paling lambat. Batas inference murni yolo11m hanya sekitar 315–327 frame/s (diukur dengan
input dummy), dan setelah ditambah konversi warna, letterbox, serta NMS, sisa sekitar 207 fps. CPU decode maupun NVDEC sama-sama
bisa menyuplai lebih dari itu, jadi keduanya menunggu GPU (GPU sekitar 90%). Untuk yolo11n, batas inference sekitar 980–1480
frame/s, sehingga yang membatasi adalah decode, dan di situ NVDEC unggul jauh.

**Kenapa batching kecil manfaatnya?**
Satu gambar 640×640 yolo11m sudah memenuhi GPU: batch-1 menghasilkan 327 frame/s, batch-5 menghasilkan 315 frame/s. Batching hanya
membantu model kecil (yolo11n: 982 → 1478), atau saat CPU terlalu sibuk memberi perintah ke GPU (jalur CPU decode). Di
mode realtime, engine batch-5 statis memproses slot kosong, sehingga beban GPU naik dan latency memburuk.

**Kenapa CPU% turun saat modelnya lebih besar?**
- *Jalur CPU decode:* biaya CPU per frame tetap (sekitar 2,2–2,4% CPU per fps). Model besar menurunkan fps, sehingga decode
  berkurang. Thread decode tidur saat antrean penuh. Di mode realtime (fps dikunci), CPU-nya hampir sama untuk semua model.
- *Jalur NVDEC:* sekitar 1 core yang terlihat sebagian besar adalah **spin-wait** CUDA, yaitu thread yang terus mengecek apakah GPU
  sudah selesai. Dengan `cudaDeviceScheduleBlockingSync`, CPU turun 25–40 poin (yolo11m: 109% → 70%), tapi fps
  juga turun 16–30%.

**Decode memakai sumber daya apa? Bukan TOPS.**
NVDEC adalah chip fixed-function terpisah dari tensor core dan CUDA core, jadi decode tidak mengurangi TOPS untuk inference.
Yang dipakai:
- kapasitas NVDEC (diukur dalam piksel atau fps per resolusi)
- VRAM sekitar 50 MB per decoder
- sedikit CUDA core untuk konversi NV12 → RGB
- bandwidth memori sekitar 3%
- sedikit CPU untuk demux

Di mesin ini, NVDEC 67% sibuk pada 569 fps 1080p, jadi kapasitasnya kira-kira 850 fps 1080p (NVIDIA menyebut sekitar 903 fps untuk Ada
kelas atas). Secara teori NVDEC cukup untuk sekitar 34 kamera 1080p25. Yang habis lebih dulu adalah GPU untuk inference.

**Kenapa di atas 8 kamera frame terbuang padahal GPU belum penuh?**
Semua thread decode dan inference berada dalam satu proses Python. CPU proses tertahan di sekitar 115–130%, pola khas program
yang terbatas oleh GIL. Selain itu, di mode realtime setiap frame tetap di-decode dan di-letterbox walaupun nantinya dibuang.
Ini dugaan kuat yang cocok dengan data, tapi belum dibuktikan dengan profiling.

---

## 5. Rekomendasi

1. **Arsitektur:** NVDEC zero-copy, satu thread decode per kamera, antrean "frame terbaru" (drop-old), dan inference
   batch 1 untuk frame mana pun yang sudah siap. Jangan memakai jalur `predict()` dengan input numpy untuk produksi.
2. **Pilih model berdasarkan akurasi.** Untuk ≤ 8 kamera × 25 fps, yolo11m masih sanggup (p95 23 ms). Kalau perlu lebih banyak
   kamera dengan yolo11m, kurangi beban GPU: INT8, input 480, atau deteksi tiap 2 frame dengan tracker di antaranya.
3. **Lebih dari 8 kamera:** pecah ke beberapa proses (misalnya 4 kamera per proses), pindahkan letterbox ke thread inference
   agar frame yang dibuang tidak diproses, atau gunakan DeepStream (C++, tanpa GIL).
4. **Monitoring di deployment:** `utilization.decoder` (sisa kapasitas decode) dan `utilization.gpu` (beban inference,
   yang akan penuh lebih dulu).
5. **Perbaiki docstring `decode_benchmark.py`** dan tandai hasil `detect_summary.csv` / `trt_summary.csv` sebagai jalur
   NVDEC host-copy, agar tidak dikutip sebagai performa NVDEC.

---

## 6. Batasan

- Input berupa file video yang di-loop dan diatur ke 25 fps, bukan RTSP. Reconnect dan packet loss belum diuji.
- Kamera ke-6 dan seterusnya memakai salinan file yang sama, tapi tiap salinan di-decode sendiri-sendiri.
- Setiap konfigurasi hanya dijalankan sekali, selama 15–20 detik. Clock GPU laptop bisa berubah karena panas atau pengaturan daya
  (tes spin-wait memberi fps lebih rendah daripada run utama).
- RAM (RSS) di run 5 kamera tidak bisa dibandingkan antar-varian, karena semuanya berjalan dalam satu proses. Run 8 kamera
  dipisah per model.
- Inference memakai `AutoBackend` Ultralytics, belum TensorRT langsung. Engine batch-5 bersifat statis. Batch dinamis (1–8) baru dipakai di `live_pipeline.py`.
- Footage sepi orang (sekitar 0,2–0,4 orang per frame), jadi biaya NMS dan tracker di adegan ramai belum terwakili.

## 7. Langkah berikutnya

1. Versi multi-proses, untuk mencari jumlah kamera sampai GPU benar-benar ≥ 90%.
2. Uji dengan RTSP sungguhan (latency end-to-end, reconnect).
3. INT8 untuk yolo11m.
4. Perbandingan dengan DeepStream (container NGC, lihat `docs/RESEARCH.md` §3).

---

## Lampiran: file dan cara menjalankan ulang

Semua perintah dijalankan dari folder `optimized_flow/`. Engine dan model ada di `models/` (tidak di-commit).

| File | Isi |
|---|---|
| `benchmarks/zero_copy_benchmark.py` | 1 kamera, 6 varian jalur frame → `results/4_zero_copy/` |
| `benchmarks/multi_stream_benchmark.py` | N kamera (`--streams`, `--fps`, `--modes realtime throughput`) → `results/5_multi_camera/` |
| `benchmarks/plot_multi_stream.py` | grafik 8 kamera dan grafik penambahan kamera |
| `live_pipeline.py`, `demo_live.py` | pipeline final (NVDEC → TensorRT → NMS di GPU) dan demo tampilan |
| `tools/build_dyn_engine.py` | build engine batch dinamis 1–8 dengan RAM kecil |

```bash
source .venv/bin/activate
python benchmarks/zero_copy_benchmark.py
python benchmarks/multi_stream_benchmark.py                        # 5 kamera, fps asli
python benchmarks/multi_stream_benchmark.py --streams 8 --fps 25 --models yolo11m --arms cpu_gpupre nvdec_zc \
    --out results/5_multi_camera/multi_stream_8cam.csv
python benchmarks/plot_multi_stream.py
```
