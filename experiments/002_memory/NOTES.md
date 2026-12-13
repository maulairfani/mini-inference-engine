# 002 Memory-bound: vector add & softmax 🧱

Catatan belajar + hasil di RTX 3050 Laptop (4 GB, 35 W), fp32, charger nyolok, 2 run.

## Konsep yang dipelajari

### Compute-bound vs memory-bound
- Compute-bound: GPU sibuk ngitung (contoh: matmul besar, Exp 001).
- Memory-bound: GPU sibuk nunggu data dari VRAM (contoh: vector add, softmax).
- Arithmetic intensity = FLOPs / byte. Vector add fp32 = 1 / 12 ≈ 0.083 -> pasti memory-bound.
- Kalau memory-bound: waktu ≈ byte yang dipindah / bandwidth VRAM.

### Hierarki memori GPU
- Register: pribadi per thread, paling cepat, paling kecil.
- Shared memory: dipakai bareng satu program/block, di dalam chip.
- L2 cache: dipakai semua thread, beberapa MB, di dalam chip.
- VRAM: 4 GB, di luar chip, paling lambat (~169 GB/s).
- Selama data belum keluar chip, aksesnya cepat.

### Kernel = satu sesi kerja
- Baca dari VRAM -> hitung di chip -> tulis ke VRAM.
- Setelah kernel selesai, isi register hilang. Kernel berikutnya harus baca ulang dari VRAM.

### Kernel fusion
- Gabung beberapa langkah jadi 1 kernel -> hasil antara nggak pernah ditulis ke VRAM.
- Contoh softmax 2x3 (6 angka):
  - naive 5 kernel: baca 34 + tulis 22 = 56 angka
  - fused 1 kernel: baca 6 + tulis 6 = 12 angka
- Matriks besar: naive ≈ 8MN, fused = 2MN -> fused ~4x lebih sedikit traffic.

### Softmax
- Kurangi max dulu biar exp nggak overflow (exp(1000) = inf di fp32).
- Reduction (max, sum) = butuh info dari seluruh baris.
- Kernel kita: 1 program = 1 baris, BLOCK_SIZE = next_power_of_2(N).
- Batas: satu baris harus muat dalam satu blok. Baris super panjang butuh online softmax.

### CUDA Graph
- Rekam urutan kernel sekali, lalu replay tanpa lewat CPU per kernel.
- Ngaruh besar kalau kernelnya kecil (overhead launch ~µs dominan).
- Syarat: shape tetap, tensor yang sama (static buffer), nggak ada logika CPU di dalamnya.

## Hasil

### 002a: vector add (GB/s, 12 byte/elemen)

| N | tanpa graph | dengan graph | Catatan |
|---|---|---|---|
| 1K | ~2-3 | ~8-13 | overhead launch dominan |
| 65K | ~85 | ~405-434 | data muat di L2 cache, bukan VRAM |
| 1M | ~159 | ~166 | |
| 8M | ~168 | ~168-169 | |
| 32M | ~169.5 | ~168-170 | plafon VRAM |

- Plafon bandwidth VRAM efektif: ~169 GB/s.
- Triton = torch (selisih < 0.1% di N besar). Memory-bound = kodenya bukan bottleneck.
- +alloc vs out= hampir sama, karena PyTorch caching allocator.

### 002c: softmax (M=4096, effective GB/s dihitung dari 2MN x 4 byte)

| N | naive | torch.softmax | triton fused | triton vs naive |
|---|---|---|---|---|
| 256 | ~35 | ~152-155 | ~152 | ~4.4x |
| 1024 | ~40 | ~164 | ~166 | ~4.1x |
| 4096 | ~41 | ~134.5 | ~167.5 | ~4.05x |
| 8192 | ~41 | ~155-157 | ~168 | ~4.1x |

- Prediksi 4x terbukti (8MN vs 2MN).
- Naive ~41 GB/s x 4 (traffic asli) ≈ 164 GB/s -> tiap kernel naive udah mentok VRAM, cuma bolak-baliknya kebanyakan.
- Triton fused ~166-168 GB/s ≈ plafon VRAM.
- Di N=4096 triton ~1.25x lebih cepat dari torch.softmax (konsisten 2 run).

## Pelajaran utama 💡
- Operasi memory-bound nggak bisa dipercepat dengan "ngitung lebih cepat".
  Satu-satunya cara: pindahin lebih sedikit byte (fusion, dtype lebih kecil).
- Angka bandwidth yang kelewat bagus = curiga cache.
- Decode LLM juga memory-bound: batas atas token/s ≈ bandwidth / ukuran bobot.
  Contoh: model 1B fp16 (~2 GB) -> ~169 / 2 ≈ 85 token/s (belum termasuk KV cache).

## Belum dijawab
- Kenapa torch.softmax turun di N=4096? (perlu profiling kernel PyTorch)
- Kenapa N=256 sedikit di bawah plafon? (dugaan: baris pendek, overhead per program)
- Efek BLOCK_SIZE / num_warps di vector add & softmax.