# 📓 NOTES: mini-inference-engine

Catatan belajar. Ditulis biar Irfani versi masa depan nggak bingung lagi 😄

---

## 🖥️ Environment

| Item | Versi |
|---|---|
| GPU | RTX 3050 Laptop, 4 GB VRAM, 35 W, sm_86 (Ampere) |
| Driver | 620.73.04 (support CUDA sampai 13.5) |
| Python | 3.12.15 (`.venv` via uv 0.13.0) |
| PyTorch | 2.15.0+cu132 |
| Triton | 3.9.0 |

Catatan setup:
- "CUDA 13.5" di `nvidia-smi` = batas maksimal yang didukung driver, bukan versi yang ter-install.
- Wheel PyTorch udah bawa library CUDA sendiri (cuBLAS, cuDNN, dll), jadi belum perlu `nvcc`.
- Index `cu128` cuma sampai torch 2.11. Pakai `cu132` buat versi terbaru.
- `uv run` otomatis pakai `.venv`, nggak perlu activate.

---

## 🧮 Matmul: C = A @ B

```
   A        @     B       =     C
(M × K)        (K × N)       (M × N)
```

- **M** = jumlah baris A = jumlah baris C
- **N** = jumlah kolom B = jumlah kolom C
- **K** = kolom A = baris B. Ini dimensi yang dijumlahin, terus "hilang" dari C
- Matmul n × n butuh sekitar **2 × n³** operasi (1 kali + 1 tambah per langkah)
- **TFLOPS** = triliun operasi per detik = ukuran seberapa efisien GPU kerja

Spoiler buat nanti: di LLM, M ≈ jumlah token. Prefill = M besar, decode = M bisa 1.

---

## 🧱 Tiling

- C dipecah jadi tile ukuran `BLOCK_M × BLOCK_N`
- **Jumlah tile** = (M / BLOCK_M) × (N / BLOCK_N) = jumlah program
- **1 tile = 1 program**, dan semua program jalan **paralel**
- Tile C(i, j) cuma butuh **blok A baris i** dan **blok B kolom j**
- **K TIDAK paralel.** Loop K jalan berurutan di dalam satu program:
  load blok A → load blok B → `acc += dot` → geser → ulangi
- `BLOCK_K` nggak nentuin jumlah tile, tapi jumlah langkah loop: K / BLOCK_K

---

## 🎟️ program_id & grid

- Kernel ditulis sekali, tapi dijalanin **banyak program sekaligus**
- Tiap program dapat "tiket" berisi nomor dari **grid**
- `grid = (2, 2)` → 4 program dengan tiket (0,0), (0,1), (1,0), (1,1)
- `tl.program_id(0)` = angka **pertama** di tiket (pid_m)
- `tl.program_id(1)` = angka **kedua** di tiket (pid_n)
- Angka di dalam kurung = **posisi di tiket**, BUKAN nilai. Mirip `tiket[0]`, `tiket[1]`
- Index mulai dari **0**: `pid_m = 1` = baris tile yang KEDUA
- Nomor tile → posisi asli: `offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)`

---

## 📍 Pointer & stride

- Di memori, matriks disimpan sebagai **satu deret panjang**, baris demi baris
- `a_ptr` = alamat elemen pertama, A[0][0]
- Alamat A[i][j] = `a_ptr + i * stride_am + j * stride_ak`
- Matriks (M, K) biasa: `stride_am = K`, `stride_ak = 1`

### Trik utama: broadcasting 🔁

```
vektor berdiri [:, None]  +  vektor tidur [None, :]  =  tabel 2D
```

Contoh: `offs_m = [2, 3]`, `offs_k = [0, 1]`, A ukuran 4×4, `a_ptr = 1000`:

```
1000 + [[ 8],  + [[0, 1]]  =  [[1008, 1009],    → A[2][0] A[2][1]
        [12]]                  [1012, 1013]]    → A[3][0] A[3][1]
```

Tanpa `[:, None]`, hasilnya cuma dipasangin satu-satu (2 alamat), bukan semua kombinasi (4 alamat).

Trik yang sama dipakai buat: `a_ptrs`, `b_ptrs`, `c_ptrs`, dan semua **mask**.

### Geser pointer di loop K
- A geser **kanan**: `a_ptrs += BLOCK_K * stride_ak` (pindah kolom = lompat 1)
- B geser **turun**: `b_ptrs += BLOCK_K * stride_bk` (pindah baris = lompat N)

### Mask
- Ngecek posisi masih di dalam matriks atau nggak
- Load: posisi di luar diisi `other=0.0` (0 nggak ngaruh ke jumlahan)
- Store: posisi di luar nggak ditulis
- Mask dibuat pakai trik broadcasting juga, cuma pakai `&`, bukan `+`

---

## 🧩 Grouped ordering

- Naive vs grouped: **hitungan per tile identik**. Yang beda cuma **urutan tile dikerjain**
- Naive = jalan per baris. Grouped = jalan turun `GROUP_M` baris dulu, baru geser kanan (bentuk kotak)
- **Blok yang di-load = jumlah baris unik + jumlah kolom unik**
- Bentuk **kotak** paling hemat → data lebih sering kepake ulang dari cache L2
- Contoh 64 program pertama di 4096 (tile 64): naive butuh 65 blok, grouped (GROUP_M=8) cuma 16
- Grouped pakai grid **1D** + rumus manual pid → (pid_m, pid_n)
- `GROUP_M = 1` = sama aja kayak naive → bisa dipakai sebagai **kontrol**
- `group_size_m = min(...)` buat grup terakhir yang nggak penuh

---

## 🧪 Hasil eksperimen

### Exp 001: naive Triton vs torch (fp16, TFLOPS, 1 run)

| Size | torch | naive |
|---|---|---|
| 512 | 6.36 | 8.43 |
| 1024 | 10.17 | 10.47 |
| 2048 | 11.32 | 8.62 |
| 4096 | 10.95 | 5.60 ⚠️ |

⚠️ Angka 4096 naive ini kemungkinan outlier. Di run-run berikutnya konsisten sekitar 7.

### Exp 001b: GROUP_M sweep (median 3x, belum pakai warm-up)

| Config | 2048 | 4096 |
|---|---|---|
| torch | 8.34 ⚠️ | 11.00 |
| naive | 8.19 | 6.84 |
| GROUP_M=1 | 8.36 | 6.76 |
| GROUP_M=2 | 9.03 | 7.87 |
| **GROUP_M=4** | **9.40** | **7.88** |
| GROUP_M=8 | 9.16 | 7.76 |
| GROUP_M=16 | 8.41 | 6.93 |

⚠️ torch 2048 biasanya sekitar 11.3. Diukur paling pertama, kemungkinan GPU belum panas.

Kesimpulan sementara:
- ✅ Kontrol lolos: GROUP_M=1 ≈ naive
- ✅ Sweet spot GROUP_M 2–8, sekitar +15% dari naive
- GROUP_M=16 kehilangan efeknya (grup terlalu tinggi, nggak kotak lagi)
- Masih jauh dari cuBLAS (sekitar 0.72x di 4096) → urutan bukan bottleneck utama
- ❌ Kesimpulan lama "grouped lebih lambat di 2048" TIDAK terbukti, kemungkinan efek urutan pengukuran

---

## 📏 Pelajaran benchmarking

- **Ukur ulang sebelum percaya.** Satu run bisa bohong
- GPU laptop 35 W: clock naik-turun karena daya & suhu
- Yang diukur pertama bisa kena GPU "dingin" → perlu **warm-up**
- **Acak urutan pengukuran** biar adil
- Laporkan **median + range**, bukan satu angka
- Cek **noise dulu** sebelum klaim speedup kecil (5–10%)
- Hasil yang terlalu bagus juga harus dicurigai (`max_abs_err = 0.0000` ternyata cuma kebetulan; error 1 langkah pembulatan fp16 itu normal)

---

## ⏭️ Next

- [ ] Re-run `group_sweep.py` versi warm-up + urutan acak (2x). Torch 2048 balik ke sekitar 11?
- [ ] Exp 001c: autotune ukuran tile, `num_warps`, `num_stages`
- [ ] Milestone 1: engine minimal, generate 100 token, ukur TTFT & TPOT