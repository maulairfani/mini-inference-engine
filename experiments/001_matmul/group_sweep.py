# Experiment 001b-sweep: GROUP_M berapa yang paling pas? 🔍
#
# GROUP_M = 1 itu sama aja kayak urutan naive (1 grup = 1 baris),
# jadi dia jadi KONTROL: harusnya hasilnya mirip naive.
#
# Biar adil:
#   - GPU dipanasin dulu sebelum ngukur (biar clock-nya udah naik)
#   - urutan pengukuran diacak (biar nggak ada yang selalu kebagian GPU "dingin")

import random
import statistics
import time

import torch
import triton

from matmul import triton_matmul as naive_matmul
from grouped import grouped_matmul


def tflops(n, ms):
    return 2 * n**3 / (ms * 1e-3) / 1e12


def warmup(seconds=2.0):
    # Kasih GPU kerjaan berat dulu biar clock-nya naik ke kecepatan normal
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    end = time.time() + seconds
    while time.time() < end:
        x @ x
        torch.cuda.synchronize()


def bench(fn, reps=3):
    times = [triton.testing.do_bench(fn) for _ in range(reps)]
    return statistics.median(times), min(times), max(times)


if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | triton {triton.__version__}")
    for n in [2048, 4096]:
        a = torch.randn(n, n, device="cuda", dtype=torch.float16)
        b = torch.randn(n, n, device="cuda", dtype=torch.float16)

        configs = [("torch", lambda: torch.matmul(a, b)), ("naive", lambda: naive_matmul(a, b))]
        for g in [1, 2, 4, 8, 16]:
            # g=g biar tiap lambda "inget" nilai g-nya sendiri
            configs.append((f"GROUP_M={g}", lambda g=g: grouped_matmul(a, b, GROUP_M=g)))

        # Compile semua kernel dulu (run pertama Triton = compile, jangan ikut diukur)
        for _, fn in configs:
            fn()
        torch.cuda.synchronize()

        warmup()

        # Ukur dengan urutan acak, tapi print-nya tetap urut biar gampang dibaca
        order = list(range(len(configs)))
        random.shuffle(order)
        results = {}
        for i in order:
            name, fn = configs[i]
            results[name] = bench(fn)

        print(f"\n== n = {n} (TFLOPS, median dari 3x, range dalam kurung) ==")
        print(f"   urutan ukur: {', '.join(configs[i][0] for i in order)}")
        for name, _ in configs:
            med, fastest, slowest = results[name]
            print(f"{name:>11} | {tflops(n, med):6.2f}  ({tflops(n, slowest):.2f} - {tflops(n, fastest):.2f})")
