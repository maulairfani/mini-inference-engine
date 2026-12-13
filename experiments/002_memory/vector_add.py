"""
Exp 002a: Vector Add, operasi memory-bound pertama kita 🚀

Tujuan:
1. Pastikan kernel Triton benar (dibandingkan dengan PyTorch).
2. Ukur effective bandwidth (GB/s) di berbagai ukuran vector.
3. Bandingkan dua cara ukur:
   - do_bench           : termasuk overhead CPU/launch
   - do_bench_cudagraph : overhead CPU jauh lebih kecil

Bytes yang dipindahkan per elemen (fp32):
  baca A (4B) + baca B (4B) + tulis C (4B) = 12 bytes
FLOPs per elemen: 1 (satu penjumlahan)
=> arithmetic intensity = 1/12 ≈ 0.083 FLOP/byte -> pasti memory-bound
"""

import random

import torch
import triton
import triton.language as tl
import triton.testing

DEVICE = "cuda"
BLOCK_SIZE = 256  # jumlah elemen per program


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------
@triton.jit
def vector_add_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    n,                          # panjang vector (argumen runtime, bukan constexpr)
    BLOCK_SIZE: tl.constexpr,   # ukuran blok harus constexpr karena dipakai di tl.arange
):
    # Program ke-berapa aku?
    pid = tl.program_id(0)

    # Elemen yang jadi tanggung jawab program ini
    # contoh: pid=2, BLOCK_SIZE=4 -> offsets = [8, 9, 10, 11]
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # Satpam: jangan sentuh elemen di luar vector
    mask = offsets < n

    # Baca dari VRAM
    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)

    # Hitung + tulis balik ke VRAM
    tl.store(c_ptr + offsets, a + b, mask=mask)


def vector_add(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None = None):
    assert a.shape == b.shape, "shape A dan B harus sama"
    assert a.is_cuda and b.is_cuda, "tensor harus di GPU"
    assert a.dtype == b.dtype, "dtype A dan B harus sama"
    assert a.is_contiguous() and b.is_contiguous(), "tensor harus contiguous"

    if out is None:
        out = torch.empty_like(a)  # alokasi baru (ada overhead-nya)

    n = a.numel()
    grid = (triton.cdiv(n, BLOCK_SIZE),)  # jumlah program = ceil(n / BLOCK_SIZE)

    # Ambil "launcher" dulu: kernel + ukuran grid
    launch = vector_add_kernel[grid]
    # Baru jalankan dengan argumennya
    launch(a, b, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def gbps(n: int, ms: float, bytes_per_elem: int = 4) -> float:
    """Effective bandwidth: 2 read + 1 write per elemen."""
    total_bytes = 3 * n * bytes_per_elem
    return total_bytes / (ms * 1e-3) / 1e9


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------
def check_correctness():
    print("== Correctness check ==")

    # Contoh kecil yang bisa dicek pakai mata
    a = torch.tensor([1, 2, 3, 4, 5], device=DEVICE, dtype=torch.float32)
    b = torch.tensor([10, 20, 30, 40, 50], device=DEVICE, dtype=torch.float32)
    print("  A       :", a.cpu().tolist())
    print("  B       :", b.cpu().tolist())
    print("  Triton  :", vector_add(a, b).cpu().tolist())
    print("  PyTorch :", (a + b).cpu().tolist())

    # Ukuran "nanggung" sengaja dipilih buat ngetes mask
    # (pas BLOCK_SIZE, kurang 1, lebih 1, ganjil, dll)
    for n in [1, 5, 255, 256, 257, 1000, 98_432, 1_048_576]:
        a = torch.randn(n, device=DEVICE, dtype=torch.float32)
        b = torch.randn(n, device=DEVICE, dtype=torch.float32)
        torch.testing.assert_close(vector_add(a, b), a + b)
        print(f"  n={n:>10,}  OK")

    print("  Correctness: PASSED! ✅\n")


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
SIZES = [2**10, 2**16, 2**20, 2**23, 2**25]  # 1K, 65K, 1M, 8M, 32M


def bench_size(n: int):
    a = torch.randn(n, device=DEVICE, dtype=torch.float32)
    b = torch.randn(n, device=DEVICE, dtype=torch.float32)
    c = torch.empty_like(a)

    # (nama, fungsi, pakai cudagraph?)
    cases = [
        ("torch  +alloc", lambda: a + b, False),
        ("triton +alloc", lambda: vector_add(a, b), False),
        ("torch  out=", lambda: torch.add(a, b, out=c), False),
        ("triton out=", lambda: vector_add(a, b, out=c), False),
        ("torch  out= [graph]", lambda: torch.add(a, b, out=c), True),
        ("triton out= [graph]", lambda: vector_add(a, b, out=c), True),
    ]

    # Warm-up: pastikan kernel sudah di-compile sebelum capture CUDA Graph
    for _, fn, _ in cases:
        fn()
    torch.cuda.synchronize()

    # Acak urutan biar nggak ada yang diuntungkan posisi
    order = list(range(len(cases)))
    random.shuffle(order)

    results = {}
    for i in order:
        name, fn, use_graph = cases[i]
        if use_graph:
            ms = triton.testing.do_bench_cudagraph(fn)
        else:
            ms = triton.testing.do_bench(fn)
        results[name] = ms

    mb = n * 4 / 1e6
    print(f"== N = {n:,} ({mb:.1f} MB per tensor) ==")
    print(f"  urutan ukur: {', '.join(cases[i][0].strip() for i in order)}")
    print(f"  {'method':<22} | {'ms':>9} | {'GB/s':>8}")
    for name, _, _ in cases:  # print dalam urutan tetap biar gampang dibaca
        ms = results[name]
        print(f"  {name:<22} | {ms:>9.4f} | {gbps(n, ms):>8.2f}")
    print()


def main():
    print(
        f"GPU: {torch.cuda.get_device_name()} | "
        f"torch {torch.__version__} | triton {triton.__version__}\n"
    )
    check_correctness()

    print("== Bandwidth benchmark (fp32, 12 bytes/elemen) ==\n")
    for n in SIZES:
        bench_size(n)


if __name__ == "__main__":
    main()