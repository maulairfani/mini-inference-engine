# Experiment 001: matrix multiply (matmul) di Triton vs PyTorch.
#
# Tujuan:
#   1. Cek apakah hasil matmul Triton kita sama dengan PyTorch.
#   2. Ukur mana yang lebih cepat.
#
# Kita menghitung C = A @ B
#   A berukuran (M, K)
#   B berukuran (K, N)
#   C berukuran (M, N)

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. Triton kernel (kode ini jalan di GPU)
# ---------------------------------------------------------------------------
#
# Ide besarnya: pecah C menjadi tile-tile kecil (misalnya 64 x 64).
# Setiap tile dihitung oleh satu "program" (sekelompok kecil thread GPU).
# Banyak program jalan bersamaan, jadi GPU menghitung banyak tile secara paralel.
#
# Untuk menghitung satu tile C, sebuah program berjalan di sepanjang dimensi K:
#   - load satu blok kecil A (BLOCK_M x BLOCK_K)
#   - load satu blok kecil B (BLOCK_K x BLOCK_N)
#   - kalikan keduanya, lalu tambahkan hasilnya ke total sementara (accumulator)
#   - geser ke blok K berikutnya, ulangi
# Di akhir, total sementara itu adalah nilai final untuk tile tersebut.

@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,   # pointer = alamat memori A, B, C di GPU
    M, N, K,               # ukuran matriks
    # Stride = berapa elemen yang harus dilompati untuk pindah satu langkah
    # di baris atau kolom. Contoh: di matriks (M, K) biasa,
    # turun satu baris = lompat K elemen, geser satu kolom = lompat 1.
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    # Ukuran tile. tl.constexpr artinya nilainya tetap saat kernel di-compile,
    # jadi Triton bisa mengoptimasi kode untuk ukuran persis ini.
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Program ini bertanggung jawab atas tile C yang mana?
    # pid_m = nomor baris tile, pid_n = nomor kolom tile.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # Index baris dan kolom yang dicakup tile ini.
    # Contoh dengan BLOCK_M = 64 dan pid_m = 2: baris 128, 129, ..., 191.
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    # Index di dalam satu blok K: 0, 1, ..., BLOCK_K - 1
    offs_k = tl.arange(0, BLOCK_K)

    # Bangun grid 2D berisi alamat memori untuk blok pertama A dan B.
    # offs_m[:, None] mengubah vektor jadi kolom (bentuk BLOCK_M x 1),
    # offs_k[None, :] tetap sebagai baris (bentuk 1 x BLOCK_K).
    # Kalau dijumlahkan, hasilnya grid alamat 2D penuh (BLOCK_M x BLOCK_K).
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    # Total sementara untuk tile ini. Pakai float32 (lebih presisi)
    # walaupun input-nya float16, supaya akurasi nggak hilang
    # saat menjumlahkan banyak angka.
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # Jalan di sepanjang K, satu blok setiap langkah.
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        # Sisa elemen K. Blok terakhir bisa lebih kecil dari BLOCK_K
        # kalau K bukan kelipatan BLOCK_K.
        k_rem = K - k * BLOCK_K

        # Load blok A dan B dari memori GPU.
        # Mask mencegah kita membaca di luar batas matriks.
        # Posisi di luar matriks diisi 0.0, dan 0 nggak mengubah hasil
        # penjumlahan, jadi hasilnya tetap benar.
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0)

        # Kalikan dua blok kecil ini dan tambahkan ke total sementara.
        # tl.dot memakai Tensor Core (hardware khusus GPU untuk matmul cepat).
        acc += tl.dot(a, b)

        # Geser pointer ke blok K berikutnya.
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # Tulis tile yang sudah selesai ke C.
    # Ubah kembali ke float16 supaya sesuai tipe output.
    # Mask mencegah kita menulis di luar batas matriks.
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


# ---------------------------------------------------------------------------
# 2. Wrapper Python (jalan di CPU, me-launch kernel di GPU)
# ---------------------------------------------------------------------------

def triton_matmul(a, b, BLOCK_M=64, BLOCK_N=64, BLOCK_K=32):
    # Ukuran dalam harus cocok: (M, K) @ (K, N)
    assert a.shape[1] == b.shape[0]
    M, K = a.shape
    _, N = b.shape

    # Buat matriks output kosong di GPU. Nanti diisi oleh kernel.
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)

    # Grid = berapa banyak program yang di-launch.
    # Satu program per tile: (jumlah baris tile, jumlah kolom tile).
    # triton.cdiv = "bagi lalu bulatkan ke atas", jadi tile yang nggak penuh
    # di pinggir matriks tetap kebagian program.
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

    # Launch kernel dengan grid ini.
    kernel = matmul_kernel[grid]
    kernel(
        a, b, c, M, N, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        # num_warps = berapa kelompok 32 thread yang mengerjakan satu program.
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4,
    )
    return c


# ---------------------------------------------------------------------------
# 3. Correctness check: apakah hasil kita sama dengan PyTorch?
# ---------------------------------------------------------------------------

def check_correctness():
    print("== Correctness ==")
    # Tes beberapa ukuran, termasuk ukuran ganjil (127, 255, 63)
    # yang nggak habis dibagi ukuran tile. Ini untuk menguji mask.
    shapes = [(512, 512, 512), (1000, 1000, 1000), (127, 255, 63), (2048, 1024, 4096)]
    all_ok = True
    for M, N, K in shapes:
        # Matriks input acak di GPU, dalam float16.
        a = torch.randn(M, K, device="cuda", dtype=torch.float16)
        b = torch.randn(K, N, device="cuda", dtype=torch.float16)

        ref = torch.matmul(a, b)     # jawaban acuan (PyTorch / cuBLAS)
        out = triton_matmul(a, b)    # jawaban kita

        # Selisih terbesar antara dua hasil.
        max_err = (out.float() - ref.float()).abs().max().item()

        # float16 nggak terlalu presisi, jadi kita izinkan selisih kecil.
        ok = torch.allclose(out, ref, atol=1e-2, rtol=1e-2)
        all_ok &= ok
        print(f"M={M:5d} N={N:5d} K={K:5d}  max_abs_err={max_err:.4f}  {'OK' if ok else 'FAIL'}")
    return all_ok


# ---------------------------------------------------------------------------
# 4. Benchmark: mana yang lebih cepat?
# ---------------------------------------------------------------------------

def benchmark():
    print("\n== Benchmark (fp16, median ms) ==")
    print(f"{'size':>6} | {'torch ms':>9} {'TFLOPS':>7} | {'triton ms':>9} {'TFLOPS':>7} | triton/torch")
    for n in [512, 1024, 2048, 4096]:
        # Matriks persegi: n x n
        a = torch.randn(n, n, device="cuda", dtype=torch.float16)
        b = torch.randn(n, n, device="cuda", dtype=torch.float16)

        # do_bench menjalankan fungsi berkali-kali (dengan warm-up dulu)
        # lalu mengembalikan waktu median dalam milidetik.
        t_torch = triton.testing.do_bench(lambda: torch.matmul(a, b))
        t_triton = triton.testing.do_bench(lambda: triton_matmul(a, b))

        # TFLOPS = triliun operasi matematika per detik.
        # Matmul matriks n x n butuh sekitar 2 * n^3 operasi
        # (satu perkalian + satu penjumlahan di setiap langkah).
        tflops = lambda ms: 2 * n**3 / (ms * 1e-3) / 1e12

        # Kolom terakhir: di atas 1.00x berarti Triton lebih cepat dari PyTorch,
        # di bawah 1.00x berarti Triton lebih lambat.
        print(f"{n:>6} | {t_torch:9.3f} {tflops(t_torch):7.2f} | {t_triton:9.3f} {tflops(t_triton):7.2f} | {t_torch / t_triton:6.2f}x")


# ---------------------------------------------------------------------------
# 5. Main: cek correctness dulu, baru benchmark.
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | triton {triton.__version__}")
    # Benchmark hanya kalau hasilnya benar.
    # Kernel yang cepat tapi hasilnya salah itu nggak berguna.
    if check_correctness():
        benchmark()
    else:
        print("\nCorrectness gagal, benchmark dilewati.")