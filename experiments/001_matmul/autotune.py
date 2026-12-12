# Experiment 001c: autotune, biar Triton yang nyari setting paling gacor 🏎️
#
# Kernelnya SAMA kayak grouped (urutan kotak). Bedanya cuma:
# ukuran tile, num_warps, dan num_stages nggak dikunci lagi.
# Kita kasih daftar kandidat, Triton nyobain satu-satu, terus pilih yang tercepat.
#
# Peserta:
#   - torch               : cuBLAS, kunci jawaban + target
#   - grouped (baseline)  : 64x64x32, GROUP_M=4, setting lama
#   - autotuned           : grouped + setting terbaik pilihan Triton

import random
import statistics
import time

import torch
import triton
import triton.language as tl

from grouped import grouped_matmul


# ===========================================================================
# 1. Daftar kandidat config
# ===========================================================================
# Shared memory per stage = (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N) * 2 byte (fp16).
# Contoh 128x128x32: (4096 + 4096) * 2 = 16 KB per stage, jadi 3 stage = 48 KB.
# Kandidatnya sengaja dipilih yang masih muat di shared memory GPU Ampere.

def cfg(bm, bn, bk, stages, warps):
    return triton.Config(
        {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_M": 4},
        num_stages=stages, num_warps=warps,
    )


CONFIGS = [
    # tile kecil-sedang, beda stages (ngetes efek pipelining doang)
    cfg(64, 64, 32, 2, 4),     # ~ mirip baseline, pipelining minim
    cfg(64, 64, 32, 4, 4),
    cfg(64, 64, 64, 3, 4),
    # tile persegi panjang
    cfg(128, 64, 32, 4, 4),
    cfg(64, 128, 32, 4, 4),
    cfg(128, 64, 64, 3, 8),
    # tile besar = reuse data lebih banyak
    cfg(128, 128, 32, 3, 8),
    cfg(128, 128, 32, 4, 8),
    cfg(128, 128, 64, 3, 8),
    # tile kecil, buat jaga-jaga kalau matriksnya kecil
    cfg(32, 64, 32, 4, 2),
]


# ===========================================================================
# 2. Kernel: isinya SAMA PERSIS kayak grouped_matmul_kernel
# ===========================================================================
# @triton.autotune = "coba semua CONFIGS, pilih yang tercepat".
# key=["M", "N", "K"] = kalau ukuran matriksnya beda, tuning ulang.
# Hasil tuning di-cache, jadi cuma lama di panggilan pertama tiap ukuran.

@triton.autotune(configs=CONFIGS, key=["M", "N", "K"])
@triton.jit
def autotuned_matmul_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # Bagian 1: pid -> tile mana (grouped ordering)
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # Bagian 2: hitung tile (sama kayak sebelumnya)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    # num_stages bikin Triton nge-load beberapa blok K ke depan
    # sambil ngitung blok yang sekarang. Kita nggak perlu nulis apa-apa,
    # cukup loop biasa, Triton yang ngatur pipelining-nya.
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_rem = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


# ===========================================================================
# 3. Wrapper
# ===========================================================================

def autotuned_matmul(a, b):
    assert a.shape[1] == b.shape[0]
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)

    # Grid-nya sekarang FUNGSI, bukan angka tetap.
    # Soalnya jumlah program tergantung ukuran tile,
    # dan ukuran tile baru ketahuan setelah Triton milih config.
    # META = isi config yang lagi dicoba / yang kepilih.
    grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)

    kernel = autotuned_matmul_kernel[grid]
    kernel(
        a, b, c, M, N, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
    )
    return c


def best_config_str():
    # Config pemenang dari tuning terakhir
    best = getattr(autotuned_matmul_kernel, "best_config", None)
    if best is None:
        return "(nggak ketahuan)"
    kw = best.kwargs
    return (f"BLOCK {kw['BLOCK_M']}x{kw['BLOCK_N']}x{kw['BLOCK_K']}, "
            f"stages={best.num_stages}, warps={best.num_warps}")


# ===========================================================================
# 4. Correctness: config apa pun yang kepilih, hasilnya harus tetap bener ✅
# ===========================================================================

def check_correctness():
    print("== Correctness check (autotuned) ==")
    shapes = [(512, 512, 512), (1000, 1000, 1000), (127, 255, 63), (1000, 3000, 500)]
    all_ok = True
    for M, N, K in shapes:
        a = torch.randn(M, K, device="cuda", dtype=torch.float16)
        b = torch.randn(K, N, device="cuda", dtype=torch.float16)
        ref = torch.matmul(a, b)
        out = autotuned_matmul(a, b)
        max_err = (out.float() - ref.float()).abs().max().item()
        ok = torch.allclose(out, ref, atol=1e-2, rtol=1e-2)
        all_ok &= ok
        print(f"M={M:5d} N={N:5d} K={K:5d}  max_abs_err={max_err:.4f}  {'OK' if ok else 'FAIL'}")
    return all_ok


# ===========================================================================
# 5. Benchmark (adil: warm-up + urutan acak, sama kayak group_sweep)
# ===========================================================================

def tflops(n, ms):
    return 2 * n**3 / (ms * 1e-3) / 1e12


def warmup(seconds=2.0):
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    end = time.time() + seconds
    while time.time() < end:
        x @ x
        torch.cuda.synchronize()


def bench(fn, reps=3):
    times = [triton.testing.do_bench(fn) for _ in range(reps)]
    return statistics.median(times), min(times), max(times)


def benchmark():
    for n in [1024, 2048, 4096]:
        a = torch.randn(n, n, device="cuda", dtype=torch.float16)
        b = torch.randn(n, n, device="cuda", dtype=torch.float16)

        configs = [
            ("torch", lambda: torch.matmul(a, b)),
            ("grouped", lambda: grouped_matmul(a, b, GROUP_M=4)),
            ("autotuned", lambda: autotuned_matmul(a, b)),
        ]

        # Panggilan pertama = compile + AUTOTUNING (bisa agak lama), jangan diukur
        for _, fn in configs:
            fn()
        torch.cuda.synchronize()
        winner = best_config_str()

        warmup()

        order = list(range(len(configs)))
        random.shuffle(order)
        results = {}
        for i in order:
            name, fn = configs[i]
            results[name] = bench(fn)

        t_torch = results["torch"][0]
        print(f"\n== n = {n} (TFLOPS, median dari 3x, range dalam kurung) ==")
        print(f"   pemenang autotune: {winner}")
        for name, _ in configs:
            med, fastest, slowest = results[name]
            print(f"{name:>10} | {tflops(n, med):6.2f}  ({tflops(n, slowest):.2f} - {tflops(n, fastest):.2f})"
                  f"  | vs torch {t_torch / med:4.2f}x")


if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | triton {triton.__version__}")
    if check_correctness():
        benchmark()
    else:
        print("\nCorrectness gagal, benchmark di-skip. Benerin dulu bro 🔧")