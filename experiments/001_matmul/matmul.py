# Experiment 001: matrix multiply (matmul) in Triton vs PyTorch.
#
# Goal:
#   1. Check that our Triton matmul gives the same result as PyTorch.
#   2. Measure how fast each one is.
#
# We compute C = A @ B
#   A has shape (M, K)
#   B has shape (K, N)
#   C has shape (M, N)

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. The Triton kernel (this code runs on the GPU)
# ---------------------------------------------------------------------------
#
# Big idea: split C into small square tiles (for example 64 x 64).
# Each tile is computed by one "program" (one small group of GPU threads).
# Many programs run at the same time, so the GPU computes many tiles in parallel.
#
# To compute one tile of C, a program walks along the K dimension:
#   - load a small block of A (BLOCK_M x BLOCK_K)
#   - load a small block of B (BLOCK_K x BLOCK_N)
#   - multiply them and add the result to a running total (the accumulator)
#   - move to the next block along K and repeat
# At the end, the running total is the final value for that tile.

@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,   # pointers = memory addresses of A, B, C on the GPU
    M, N, K,               # matrix sizes
    # Strides tell us how many elements to jump to move one step
    # in a row or a column. Example: in a normal (M, K) matrix,
    # moving down one row = jump K elements, moving right one column = jump 1.
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    # Tile sizes. tl.constexpr means the value is fixed when the kernel
    # is compiled, so Triton can optimize the code for these exact sizes.
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Which tile of C is this program responsible for?
    # pid_m = tile row number, pid_n = tile column number.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # Row indexes and column indexes covered by this tile.
    # Example with BLOCK_M = 64 and pid_m = 2: rows 128, 129, ..., 191.
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    # Index inside one K block: 0, 1, ..., BLOCK_K - 1
    offs_k = tl.arange(0, BLOCK_K)

    # Build a 2D grid of memory addresses for the first block of A and B.
    # offs_m[:, None] turns a row vector into a column (shape BLOCK_M x 1),
    # offs_k[None, :] keeps it as a row (shape 1 x BLOCK_K).
    # Adding them gives a full 2D grid of addresses (BLOCK_M x BLOCK_K).
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    # The running total for this tile. We use float32 (more precise)
    # even though the inputs are float16, to avoid losing accuracy
    # when adding many numbers together.
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # Walk along K, one block at a time.
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        # How many K elements are left. The last block may be smaller
        # than BLOCK_K if K is not a multiple of BLOCK_K.
        k_rem = K - k * BLOCK_K

        # Load blocks of A and B from GPU memory.
        # The mask stops us from reading outside the matrix.
        # Positions outside the matrix are filled with 0.0,
        # and 0 does not change the sum, so the result stays correct.
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0)

        # Multiply the two small blocks and add to the running total.
        # tl.dot uses the GPU's Tensor Cores (special fast matmul hardware).
        acc += tl.dot(a, b)

        # Move the pointers to the next block along K.
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # Write the finished tile into C.
    # Convert back to float16 to match the output type.
    # The mask stops us from writing outside the matrix.
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


# ---------------------------------------------------------------------------
# 2. Python wrapper (runs on the CPU, launches the kernel on the GPU)
# ---------------------------------------------------------------------------

def triton_matmul(a, b, BLOCK_M=64, BLOCK_N=64, BLOCK_K=32):
    # Inner sizes must match: (M, K) @ (K, N)
    assert a.shape[1] == b.shape[0]
    M, K = a.shape
    _, N = b.shape

    # Create an empty output matrix on the GPU. The kernel will fill it.
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)

    # The grid = how many programs to launch.
    # One program per tile: (number of tile rows, number of tile columns).
    # triton.cdiv is "divide and round up", so partial tiles at the edges
    # still get a program.
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

    # Launch the kernel with this grid.
    kernel = matmul_kernel[grid]
    kernel(
        a, b, c, M, N, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        # num_warps = how many groups of 32 threads work on one program.
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, num_warps=4,
    )
    return c


# ---------------------------------------------------------------------------
# 3. Correctness check: is our result the same as PyTorch?
# ---------------------------------------------------------------------------

def check_correctness():
    print("== Correctness ==")
    # Test different shapes, including odd sizes (127, 255, 63)
    # that do not divide evenly into tiles. These test the masks.
    shapes = [(512, 512, 512), (1000, 1000, 1000), (127, 255, 63), (2048, 1024, 4096)]
    all_ok = True
    for M, N, K in shapes:
        # Random input matrices on the GPU, in float16.
        a = torch.randn(M, K, device="cuda", dtype=torch.float16)
        b = torch.randn(K, N, device="cuda", dtype=torch.float16)

        ref = torch.matmul(a, b)     # reference answer (PyTorch / cuBLAS)
        out = triton_matmul(a, b)    # our answer

        # Biggest difference between the two results.
        max_err = (out.float() - ref.float()).abs().max().item()

        # float16 is not very precise, so we allow a small difference.
        ok = torch.allclose(out, ref, atol=1e-2, rtol=1e-2)
        all_ok &= ok
        print(f"M={M:5d} N={N:5d} K={K:5d}  max_abs_err={max_err:.4f}  {'OK' if ok else 'FAIL'}")
    return all_ok


# ---------------------------------------------------------------------------
# 4. Benchmark: which one is faster?
# ---------------------------------------------------------------------------

def benchmark():
    print("\n== Benchmark (fp16, median ms) ==")
    print(f"{'size':>6} | {'torch ms':>9} {'TFLOPS':>7} | {'triton ms':>9} {'TFLOPS':>7} | triton/torch")
    for n in [512, 1024, 2048, 4096]:
        # Square matrices: n x n
        a = torch.randn(n, n, device="cuda", dtype=torch.float16)
        b = torch.randn(n, n, device="cuda", dtype=torch.float16)

        # do_bench runs the function many times (with warm-up first)
        # and returns the median time in milliseconds.
        t_torch = triton.testing.do_bench(lambda: torch.matmul(a, b))
        t_triton = triton.testing.do_bench(lambda: triton_matmul(a, b))

        # TFLOPS = trillions of math operations per second.
        # A matmul of n x n matrices needs about 2 * n^3 operations
        # (one multiply + one add for each step).
        tflops = lambda ms: 2 * n**3 / (ms * 1e-3) / 1e12

        # Last column: above 1.00x means Triton is faster than PyTorch,
        # below 1.00x means Triton is slower.
        print(f"{n:>6} | {t_torch:9.3f} {tflops(t_torch):7.2f} | {t_triton:9.3f} {tflops(t_triton):7.2f} | {t_torch / t_triton:6.2f}x")


# ---------------------------------------------------------------------------
# 5. Main: check correctness first, then benchmark.
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | triton {triton.__version__}")
    # Only benchmark if the results are correct.
    # A fast kernel that gives wrong answers is useless.
    if check_correctness():
        benchmark()
    else:
        print("\nCorrectness failed, skipping benchmark.")
