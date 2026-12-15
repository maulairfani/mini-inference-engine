"""
Exp 002d: Online softmax, baca baris sepotong-sepotong 🧩

Masalah kernel 002c (1 blok):
  satu baris harus muat sekaligus di chip -> baris panjang = register meledak.

Online softmax:
  PASS 1: baca baris per potongan, update (m, d) berjalan
          m_baru = max(m_lama, x)
          d_baru = d_lama * exp(m_lama - m_baru) + exp(x - m_baru)
  PASS 2: baca baris lagi, tulis y = exp(x - m) / d

Traffic: baca 2x + tulis 1x = 3MN (vs 2MN kernel 1 blok, vs 8MN naive)
Bonus: panjang baris berapa pun bisa, karena yang ada di chip cuma 1 potongan.
"""

import random

import torch
import triton
import triton.language as tl
import triton.testing

from softmax import softmax_triton  # kernel 1-blok dari 002c, buat pembanding

DEVICE = "cuda"
BLOCK_SIZE = 1024  # ukuran satu potongan (tetap, berapa pun panjang barisnya)
NEG_INF = tl.constexpr(float("-inf"))


# ---------------------------------------------------------------------------
# Kernel: satu program = satu baris, baris dibaca per potongan
# ---------------------------------------------------------------------------
@triton.jit
def online_softmax_kernel(
    x_ptr,
    y_ptr,
    x_row_stride,
    y_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = x_ptr + row * x_row_stride
    y_row = y_ptr + row * y_row_stride
    offs = tl.arange(0, BLOCK_SIZE)

    # Tiap jalur punya (m, d) sendiri
    m_vec = tl.full([BLOCK_SIZE], NEG_INF, tl.float32)  # max sementara
    d_vec = tl.zeros([BLOCK_SIZE], dtype=tl.float32)    # sum sementara

    # ---------------- PASS 1: cari m dan d dalam sekali baca ----------------
    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + offs
        mask = cols < n_cols
        x = tl.load(x_row + cols, mask=mask, other=NEG_INF)

        m_new = tl.maximum(m_vec, x)

        # Jalur yang belum pernah lihat angka valid: m_new = -inf.
        # -inf - (-inf) = nan, jadi pakai 0 sebagai pengganti (hasil exp tetap 0).
        m_safe = tl.where(m_new == NEG_INF, 0.0, m_new)

        # Trik koreksi: sum lama dikali exp(m_lama - m_baru), lalu tambah yang baru
        d_vec = d_vec * tl.exp(m_vec - m_safe) + tl.exp(x - m_safe)
        m_vec = m_new

    # Gabung semua jalur jadi satu (m, d) untuk baris ini, pakai trik koreksi yang sama
    m_row = tl.max(m_vec, axis=0)
    d_row = tl.sum(d_vec * tl.exp(m_vec - m_row), axis=0)

    # ---------------- PASS 2: baca lagi, tulis hasil ----------------
    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + offs
        mask = cols < n_cols
        x = tl.load(x_row + cols, mask=mask, other=NEG_INF)
        y = tl.exp(x - m_row) / d_row
        tl.store(y_row + cols, y, mask=mask)


def softmax_online(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 2 and x.is_cuda and x.dtype == torch.float32
    assert x.stride(1) == 1, "kolom harus berurutan di memori"
    n_rows, n_cols = x.shape
    y = torch.empty_like(x)

    grid = (n_rows,)  # satu program per baris

    launch = online_softmax_kernel[grid]
    launch(
        x, y,
        x.stride(0), y.stride(0),
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=4,
    )
    return y


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------
def check_correctness():
    print("== Correctness check ==")

    # Contoh dari penjelasan: [1, 3, 2, 5]
    x = torch.tensor([[1.0, 3.0, 2.0, 5.0]], device=DEVICE)
    y = softmax_online(x)
    print("  x      :", x[0].cpu().tolist())
    print("  online :", [round(v, 4) for v in y[0].cpu().tolist()])
    print("  torch  :", [round(v, 4) for v in torch.softmax(x, dim=1)[0].cpu().tolist()])

    # Panjang nanggung: < BLOCK, = BLOCK, BLOCK+1, beberapa potongan, baris sangat panjang
    shapes = [
        (1, 1), (3, 5), (7, 1000), (4, 1024), (4, 1025),
        (16, 4096), (8, 10_000), (2, 100_000),
    ]
    for m, n in shapes:
        for scale in [1.0, 100.0]:
            x = torch.randn(m, n, device=DEVICE) * scale
            torch.testing.assert_close(softmax_online(x), torch.softmax(x, dim=1))
        print(f"  shape=({m:>3}, {n:>7,})  OK (scale 1 & 100)")

    # Max muncul di potongan terakhir -> koreksi harus kepake
    x = torch.zeros(1, 5000, device=DEVICE)
    x[0, -1] = 50.0
    torch.testing.assert_close(softmax_online(x), torch.softmax(x, dim=1))
    print("  max di potongan terakhir  OK")

    # Angka besar -> tidak boleh overflow
    x = torch.tensor([[1000.0, 1001.0, 1002.0]], device=DEVICE)
    y = softmax_online(x)
    assert torch.isfinite(y).all(), "overflow!"
    print("  x=[1000,1001,1002] ->", [round(v, 3) for v in y[0].cpu().tolist()], "(no inf ✅)")

    print("  Correctness: PASSED! ✅\n")


# ---------------------------------------------------------------------------
# Benchmark: total elemen tetap (128 MB per tensor), baris makin panjang
# ---------------------------------------------------------------------------
TOTAL = 2**25  # 33.5M elemen fp32 = 134 MB per tensor
N_LIST = [1024, 4096, 16384, 65536, 131072]


def gbps(m: int, n: int, ms: float) -> float:
    # effective: traffic minimum 2MN (baca 1x + tulis 1x), fp32 = 4 byte
    return 2 * m * n * 4 / (ms * 1e-3) / 1e9


def bench_shape(n: int):
    m = TOTAL // n
    x = torch.randn(m, n, device=DEVICE, dtype=torch.float32)

    cases = [
        ("torch.softmax", lambda: torch.softmax(x, dim=1)),
        ("triton 1-blok", lambda: softmax_triton(x)),
        ("triton online", lambda: softmax_online(x)),
    ]

    # Warm-up (compile). Kernel 1-blok di baris panjang bisa lama/gagal -> tangkap
    ok = {}
    for name, fn in cases:
        try:
            fn()
            ok[name] = True
        except Exception as e:  # noqa: BLE001
            ok[name] = False
            print(f"  [{name}] gagal: {type(e).__name__}: {str(e)[:80]}")
    torch.cuda.synchronize()

    order = [i for i in range(len(cases)) if ok[cases[i][0]]]
    random.shuffle(order)

    results = {}
    for i in order:
        name, fn = cases[i]
        results[name] = triton.testing.do_bench(fn)

    torch_ms = results.get("torch.softmax")
    print(f"== M={m:,}, N={n:,} (baris = {n * 4 / 1024:.0f} KB) ==")
    print(f"  urutan ukur: {', '.join(cases[i][0] for i in order)}")
    print(f"  {'method':<14} | {'ms':>8} | {'eff GB/s':>8} | vs torch")
    for name, _ in cases:
        if name not in results:
            print(f"  {name:<14} | {'-':>8} | {'-':>8} |   -")
            continue
        ms = results[name]
        ratio = f"{torch_ms / ms:>5.2f}x" if torch_ms else "  -"
        print(f"  {name:<14} | {ms:>8.4f} | {gbps(m, n, ms):>8.1f} | {ratio}")
    print()


def main():
    print(
        f"GPU: {torch.cuda.get_device_name()} | "
        f"torch {torch.__version__} | triton {triton.__version__}\n"
    )
    check_correctness()

    print("== Benchmark (fp32, eff GB/s = 2MN x 4B / waktu, plafon VRAM ~169) ==\n")
    for n in N_LIST:
        bench_shape(n)


if __name__ == "__main__":
    main()