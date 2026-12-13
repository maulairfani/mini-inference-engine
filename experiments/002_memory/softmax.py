"""
Exp 002c: Softmax, reduction pertama kita 🧮

Pertanyaan utama:
  Berapa kali data bolak-balik ke VRAM?
  - naive (5 op PyTorch terpisah) : ~5MN baca + ~3MN tulis = ~8MN elemen
  - fused (1 kernel Triton)       :   MN baca +   MN tulis = 2MN elemen
  => prediksi: fused bisa sampai ~4x lebih cepat dari naive

Bandwidth dihitung pakai traffic MINIMUM (2MN x 4 byte) untuk semua method,
jadi angkanya "effective bandwidth", bukan traffic asli.
"""

import random

import torch
import triton
import triton.language as tl
import triton.testing

DEVICE = "cuda"


# ---------------------------------------------------------------------------
# Kernel: satu program = satu baris
# ---------------------------------------------------------------------------
@triton.jit
def softmax_kernel(
    x_ptr,
    y_ptr,
    x_row_stride,             # loncatan (dalam elemen) dari satu baris ke baris berikutnya
    y_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr, # power of 2, >= n_cols (satu baris muat dalam satu blok)
):
    row = tl.program_id(0)                 # baris ke-berapa yang aku kerjakan
    cols = tl.arange(0, BLOCK_SIZE)        # [0, 1, 2, ..., BLOCK_SIZE-1]
    mask = cols < n_cols                   # satpam: kolom di luar matriks diabaikan

    # 1x baca dari VRAM. Kolom di luar mask diisi -inf supaya:
    #   - tidak menang di max
    #   - exp(-inf) = 0, jadi tidak ikut di sum
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=-float("inf"))

    # Semua langkah di bawah terjadi di register, tanpa bolak-balik ke VRAM
    x_max = tl.max(x, axis=0)              # reduction 1: max
    num = tl.exp(x - x_max)                # stabil secara numerik
    den = tl.sum(num, axis=0)              # reduction 2: sum
    y = num / den

    # 1x tulis ke VRAM
    tl.store(y_ptr + row * y_row_stride + cols, y, mask=mask)


def softmax_triton(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 2 and x.is_cuda
    n_rows, n_cols = x.shape
    y = torch.empty_like(x)

    BLOCK_SIZE = triton.next_power_of_2(n_cols)  # contoh: 1000 -> 1024

    # Baris panjang = lebih banyak elemen per program, jadi kasih lebih banyak warp
    num_warps = 4
    if BLOCK_SIZE >= 2048:
        num_warps = 8
    if BLOCK_SIZE >= 4096:
        num_warps = 16

    grid = (n_rows,)  # satu program per baris

    launch = softmax_kernel[grid]
    launch(
        x, y,
        x.stride(0), y.stride(0),
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    return y


# ---------------------------------------------------------------------------
# Naive: 5 operasi terpisah, tiap operasi = 1 kernel = bolak-balik ke VRAM
# ---------------------------------------------------------------------------
def softmax_naive(x: torch.Tensor) -> torch.Tensor:
    x_max = x.max(dim=1, keepdim=True).values  # baca MN, tulis M
    z = x - x_max                              # baca MN+M, tulis MN
    num = torch.exp(z)                         # baca MN, tulis MN
    den = num.sum(dim=1, keepdim=True)         # baca MN, tulis M
    return num / den                           # baca MN+M, tulis MN


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------
def check_correctness():
    print("== Correctness check ==")

    # Contoh kecil yang bisa dicek manual
    x = torch.tensor([[1.0, 2.0, 3.0]], device=DEVICE)
    print("  x       :", x.cpu().tolist())
    print("  triton  :", [[round(v, 3) for v in r] for r in softmax_triton(x).cpu().tolist()])
    print("  torch   :", [[round(v, 3) for v in r] for r in torch.softmax(x, dim=1).cpu().tolist()])

    # Ukuran nanggung (ngetes mask) + angka besar (ngetes stabilitas numerik)
    shapes = [(1, 1), (3, 5), (7, 1000), (128, 781), (1823, 1024), (64, 4096)]
    for m, n in shapes:
        for scale in [1.0, 100.0]:
            x = torch.randn(m, n, device=DEVICE) * scale
            torch.testing.assert_close(softmax_triton(x), torch.softmax(x, dim=1))
            torch.testing.assert_close(softmax_naive(x), torch.softmax(x, dim=1))
        print(f"  shape=({m:>4}, {n:>4})  OK (scale 1 & 100)")

    # Tes ekstrem: angka 1000-an, versi tanpa kurang-max bakal overflow
    x = torch.tensor([[1000.0, 1001.0, 1002.0]], device=DEVICE)
    y = softmax_triton(x)
    assert torch.isfinite(y).all(), "overflow!"
    print("  x=[1000,1001,1002] ->", [round(v, 3) for v in y[0].cpu().tolist()], "(no inf ✅)")

    print("  Correctness: PASSED! ✅\n")


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
M = 4096
N_LIST = [256, 512, 1024, 2048, 4096, 8192]


def gbps(m: int, n: int, ms: float) -> float:
    # traffic minimum: baca MN + tulis MN, fp32 = 4 byte
    return 2 * m * n * 4 / (ms * 1e-3) / 1e9


def bench_shape(m: int, n: int):
    x = torch.randn(m, n, device=DEVICE, dtype=torch.float32)

    cases = [
        ("naive (5 op)", lambda: softmax_naive(x)),
        ("torch.softmax", lambda: torch.softmax(x, dim=1)),
        ("triton fused", lambda: softmax_triton(x)),
    ]

    # Warm-up (termasuk compile Triton)
    for _, fn in cases:
        fn()
    torch.cuda.synchronize()

    order = list(range(len(cases)))
    random.shuffle(order)

    results = {}
    for i in order:
        name, fn = cases[i]
        results[name] = triton.testing.do_bench(fn)

    naive_ms = results["naive (5 op)"]
    mb = m * n * 4 / 1e6
    print(f"== M={m}, N={n} ({mb:.1f} MB per tensor) ==")
    print(f"  urutan ukur: {', '.join(cases[i][0] for i in order)}")
    print(f"  {'method':<14} | {'ms':>8} | {'GB/s':>7} | vs naive")
    for name, _ in cases:
        ms = results[name]
        print(f"  {name:<14} | {ms:>8.4f} | {gbps(m, n, ms):>7.1f} | {naive_ms / ms:>5.2f}x")
    print()


def main():
    print(
        f"GPU: {torch.cuda.get_device_name()} | "
        f"torch {torch.__version__} | triton {triton.__version__}\n"
    )
    check_correctness()

    print("== Benchmark (fp32, effective GB/s = 2MN x 4B / waktu) ==\n")
    for n in N_LIST:
        bench_shape(M, n)


if __name__ == "__main__":
    main()