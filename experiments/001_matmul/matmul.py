# Experiment 001: Triton vs PyTorch, matmul showdown 🥊
#
# Misi:
#   1. Hasil Triton harus sama kayak PyTorch. Cepet tapi salah? Buang.
#   2. Ukur siapa yang paling ngebut.
#
# Rumusnya: C = A @ B
#   A ukurannya (M, K)
#   B ukurannya (K, N)
#   C ukurannya (M, N)

import torch
import triton
import triton.language as tl


# ===========================================================================
# 1. Triton kernel, ini yang jalan di GPU 🚀
# ===========================================================================
#
# Ide besarnya: pecah C jadi tile-tile kecil (misal 64 x 64).
# Tiap tile dikerjain sama satu "program" (geng kecil thread GPU).
# Ratusan program jalan barengan, jadi paralelnya gila-gilaan.
#
# Cara satu program ngitung satu tile C:
#   - load blok kecil A (BLOCK_M x BLOCK_K)
#   - load blok kecil B (BLOCK_K x BLOCK_N)
#   - kaliin, terus tambahin ke total sementara (accumulator)
#   - geser ke blok K berikutnya, ulangi sampe habis
# Pas finish, total sementara itu = jawaban final buat tile itu.

@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,   # pointer = alamat rumah A, B, C di memori GPU
    M, N, K,               # ukuran matriks
    # Stride = berapa elemen yang harus dilompatin buat pindah satu langkah.
    # Contoh di matriks (M, K) biasa:
    # turun 1 baris = lompat K elemen, geser 1 kolom = lompat 1.
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    # Ukuran tile. tl.constexpr = nilainya dikunci pas compile,
    # jadi Triton bisa optimasi kodenya pas banget buat ukuran ini.
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Gue kebagian tile yang mana nih?
    # pid_m = nomor baris tile, pid_n = nomor kolom tile.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # Index baris & kolom yang jadi tanggung jawab tile ini.
    # Contoh: BLOCK_M = 64, pid_m = 2 -> baris 128, 129, ..., 191.
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    # Index di dalam satu blok K: 0, 1, ..., BLOCK_K - 1
    offs_k = tl.arange(0, BLOCK_K)

    # Bikin peta alamat 2D buat blok pertama A dan B.
    # offs_m[:, None] -> jadi kolom (bentuk BLOCK_M x 1)
    # offs_k[None, :] -> tetap baris (bentuk 1 x BLOCK_K)
    # Dijumlahin = grid alamat 2D lengkap (BLOCK_M x BLOCK_K).
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    # Celengan buat total sementara tile ini.
    # Pakai float32 (lebih presisi) walaupun input-nya float16,
    # biar akurasinya nggak bocor pas ngejumlahin ribuan angka.
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # Jalan terus sepanjang K, satu blok per langkah. Gaskeun.
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        # Sisa elemen K. Blok terakhir bisa lebih pendek
        # kalau K bukan kelipatan BLOCK_K.
        k_rem = K - k * BLOCK_K

        # Load blok A dan B dari memori GPU.
        # Mask = satpam: baca di luar matriks? Ditolak.
        # Posisi di luar diisi 0.0, dan 0 nggak ngaruh ke hasil jumlahan,
        # jadi jawabannya tetap bener.
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0)

        # Tensor Core go brrr ⚡
        # tl.dot pakai hardware khusus GPU buat matmul ngebut.
        acc += tl.dot(a, b)

        # Geser pointer ke blok K berikutnya.
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # Finish. Tulis tile yang udah jadi ke C.
    # Balikin ke float16 biar sesuai tipe output.
    # Satpam mask beraksi lagi: nulis di luar matriks? No way.
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


# ===========================================================================
# 2. Wrapper Python, jalan di CPU, tugasnya nge-launch kernel ke GPU
# ===========================================================================

def triton_matmul(a, b, BLOCK_M=64, BLOCK_N=64, BLOCK_K=32):
    # Ukuran dalam wajib cocok: (M, K) @ (K, N). Nggak cocok? Crash.
    assert a.shape[1] == b.shape[0]
    M, K = a.shape
    _, N = b.shape

    # Siapin matriks output kosong di GPU, nanti kernel yang ngisi.
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)

    # Grid = berapa banyak program yang diterjunkan.
    # Satu program per tile: (jumlah baris tile, jumlah kolom tile).
    # triton.cdiv = "bagi terus bulatin ke atas",
    # jadi tile pinggiran yang nggak penuh tetap kebagian program.
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

    # Launch!
    kernel = matmul_kernel[grid]
    kernel(
        a, b, c, M, N, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        # num_warps = berapa geng (1 geng = 32 thread) yang ngerjain satu program
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4,
    )
    return c


# ===========================================================================
# 3. Correctness check: hasil kita bener nggak nih? ✅
# ===========================================================================

def check_correctness():
    print("== Correctness check ==")
    # Tes berbagai ukuran, termasuk ukuran aneh (127, 255, 63)
    # yang nggak habis dibagi tile. Ini ujian buat si satpam mask.
    shapes = [(512, 512, 512), (1000, 1000, 1000), (127, 255, 63), (2048, 1024, 4096)]
    all_ok = True
    for M, N, K in shapes:
        # Matriks acak di GPU, float16
        a = torch.randn(M, K, device="cuda", dtype=torch.float16)
        b = torch.randn(K, N, device="cuda", dtype=torch.float16)

        ref = torch.matmul(a, b)     # kunci jawaban (PyTorch / cuBLAS)
        out = triton_matmul(a, b)    # jawaban kita

        # Selisih paling gede antara dua hasil
        max_err = (out.float() - ref.float()).abs().max().item()

        # float16 itu nggak terlalu presisi, jadi selisih kecil masih dimaafkan.
        ok = torch.allclose(out, ref, atol=1e-2, rtol=1e-2)
        all_ok &= ok
        print(f"M={M:5d} N={N:5d} K={K:5d}  max_abs_err={max_err:.4f}  {'OK' if ok else 'FAIL'}")
    return all_ok


# ===========================================================================
# 4. Benchmark: siapa paling ngebut? 🏎️
# ===========================================================================

def benchmark():
    print("\n== Benchmark (fp16, median ms) ==")
    print(f"{'size':>6} | {'torch ms':>9} {'TFLOPS':>7} | {'triton ms':>9} {'TFLOPS':>7} | triton/torch")
    for n in [512, 1024, 2048, 4096]:
        # Matriks persegi: n x n
        a = torch.randn(n, n, device="cuda", dtype=torch.float16)
        b = torch.randn(n, n, device="cuda", dtype=torch.float16)

        # do_bench = jalanin fungsi berkali-kali (pemanasan dulu),
        # terus kasih waktu median dalam milidetik.
        t_torch = triton.testing.do_bench(lambda: torch.matmul(a, b))
        t_triton = triton.testing.do_bench(lambda: triton_matmul(a, b))

        # TFLOPS = triliun operasi matematika per detik.
        # Matmul n x n butuh sekitar 2 * n^3 operasi
        # (1 kali + 1 tambah di tiap langkah).
        tflops = lambda ms: 2 * n**3 / (ms * 1e-3) / 1e12

        # Kolom terakhir: di atas 1.00x = Triton menang,
        # di bawah 1.00x = Triton kena smackdown.
        print(f"{n:>6} | {t_torch:9.3f} {tflops(t_torch):7.2f} | {t_triton:9.3f} {tflops(t_triton):7.2f} | {t_torch / t_triton:6.2f}x")


# ===========================================================================
# 5. Main: cek bener dulu, baru adu cepet
# ===========================================================================

if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | triton {triton.__version__}")
    # Benchmark cuma kalau hasilnya bener.
    # Kernel ngebut tapi jawabannya salah = sampah.
    if check_correctness():
        benchmark()
    else:
        print("\nCorrectness gagal, benchmark di-skip. Benerin dulu bro 🔧")