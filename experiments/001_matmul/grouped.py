# Experiment 001b: grouped ordering, rematch lawan cuBLAS 🥊
#
# Yang diubah CUMA urutan program. Ukuran tile tetap 64x64x32,
# biar kita tahu efek grouped ordering doang, bukan efek yang lain.

import torch
import triton
import triton.language as tl

from matmul import triton_matmul as naive_matmul  # versi lama dari exp001


@triton.jit
def grouped_matmul_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # Bedanya di sini: grid-nya 1D. Tiap program cuma dapat satu nomor (pid),
    # terus kita sendiri yang nentuin nomor itu ngerjain tile yang mana.
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)   # jumlah baris tile
    num_pid_n = tl.cdiv(N, BLOCK_N)   # jumlah kolom tile

    # Program dikelompokin per grup: GROUP_M baris tile x semua kolom tile.
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group        # gue di grup ke berapa?
    first_pid_m = group_id * GROUP_M          # baris tile pertama di grup ini
    # Grup terakhir bisa lebih pendek kalau jumlah baris tile nggak habis dibagi GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)

    # Di dalam grup, jalannya TURUN dulu (kolom demi kolom), baru geser kanan.
    # Jadi program yang jalan barengan pakai data A dan B yang mirip-mirip,
    # dan data itu kemungkinan masih nongkrong di cache L2.
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # ---- Dari sini ke bawah SAMA PERSIS kayak kernel naive ----
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_rem = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def grouped_matmul(a, b, BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, GROUP_M=8):
    assert a.shape[1] == b.shape[0]
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)

    # Grid 1D: total program = jumlah tile, urutannya diatur di dalam kernel.
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)

    kernel = grouped_matmul_kernel[grid]
    kernel(
        a, b, c, M, N, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, GROUP_M=GROUP_M, num_warps=4,
    )
    return c


def check_correctness():
    print("== Correctness check (grouped) ==")
    # Termasuk ukuran aneh buat ngetes grup terakhir yang nggak penuh
    shapes = [(512, 512, 512), (1000, 1000, 1000), (127, 255, 63), (2048, 1024, 4096), (1000, 3000, 500)]
    all_ok = True
    for M, N, K in shapes:
        a = torch.randn(M, K, device="cuda", dtype=torch.float16)
        b = torch.randn(K, N, device="cuda", dtype=torch.float16)
        ref = torch.matmul(a, b)
        out = grouped_matmul(a, b)
        max_err = (out.float() - ref.float()).abs().max().item()
        ok = torch.allclose(out, ref, atol=1e-2, rtol=1e-2)
        all_ok &= ok
        print(f"M={M:5d} N={N:5d} K={K:5d}  max_abs_err={max_err:.4f}  {'OK' if ok else 'FAIL'}")
    return all_ok


def benchmark():
    print("\n== Benchmark (fp16, TFLOPS, makin gede makin ngebut) ==")
    print(f"{'size':>6} | {'torch':>7} | {'naive':>7} | {'grouped':>7} | grouped/naive | grouped/torch")
    for n in [512, 1024, 2048, 4096]:
        a = torch.randn(n, n, device="cuda", dtype=torch.float16)
        b = torch.randn(n, n, device="cuda", dtype=torch.float16)

        t_torch = triton.testing.do_bench(lambda: torch.matmul(a, b))
        t_naive = triton.testing.do_bench(lambda: naive_matmul(a, b))
        t_grouped = triton.testing.do_bench(lambda: grouped_matmul(a, b))

        tflops = lambda ms: 2 * n**3 / (ms * 1e-3) / 1e12
        print(
            f"{n:>6} | {tflops(t_torch):7.2f} | {tflops(t_naive):7.2f} | {tflops(t_grouped):7.2f} | "
            f"{t_naive / t_grouped:12.2f}x | {t_torch / t_grouped:12.2f}x"
        )


if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | triton {triton.__version__}")
    if check_correctness():
        benchmark()
    else:
        print("\nCorrectness gagal, benchmark di-skip. Benerin dulu bro 🔧")
