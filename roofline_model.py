import time
import re
import subprocess
import numpy as np
import numba
from numba import njit, prange
from threadpoolctl import threadpool_limits
import matplotlib.pyplot as plt
import psutil

PHYS_CORES = psutil.cpu_count(logical=False)

def best_time(fn, reps=7):
    fn() # Run once to warm up / compile, then return the fastest of `reps` runs
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)

# ---------------------------------------------------------------
# 1. Peak compute roof: a large dgemm (BLAS), which runs near the
#    CPU's floating-point limit. FLOPs = 2 * n^3.
# ---------------------------------------------------------------
n = 2048
rng = np.random.default_rng(0)
A = rng.standard_normal((n, n))
B = rng.standard_normal((n, n))

with threadpool_limits(limits=PHYS_CORES, user_api="blas"):
    t = best_time(lambda: A @ B)

PEAK_COMPUTE_ROOF = round(2.0 * n**3 / t / 1e9, 1)

# ---------------------------------------------------------------
# 2. Bandwidth roofs: a triad (a = a*s + b) on arrays sized to fit
#    in each cache level, or far larger than L3 for DRAM.
#    Bytes per pass: read a, read b, write a = 3 * 8 * n.
# ---------------------------------------------------------------
@njit(parallel=True, fastmath=True)
def triad(a, b, s, reps):
    for _ in range(reps):
        for i in prange(a.shape[0]):
            a[i] = a[i] * s + b[i]

def bandwidth(n, threads, target_bytes=2e9):
    numba.set_num_threads(threads)
    a = np.random.rand(n)
    b = np.random.rand(n)
    bytes_per_pass = 3 * 8 * n
    reps = max(1, int(target_bytes / bytes_per_pass))
    t = best_time(lambda: triad(a, b, 0.5, reps), reps=5)
    return bytes_per_pass * reps / t / 1e9

def get_L3_cache_size(): # TODO: not Mac-compliant
    L3CacheSize = subprocess.run(
        ['powershell', '-Command',
            '(Get-CimInstance Win32_Processor | Select-Object L3CacheSize)'],
        capture_output=True, text=True
    ).stdout

    return re.findall(r'-?\d+(?:\.\d+)?', L3CacheSize)[1]

def num_doubles():
    L3_CACHE_KB = get_L3_cache_size()
    big_array_kb = L3_CACHE_KB * 16 # need array much bigger than L3
    big_array_b = int(big_array_kb * 1024)
    array_per_core_b = big_array_b / PHYS_CORES # type: ignore
    num_doubles = int(array_per_core_b / 16)
    return num_doubles

try:
    BANDWIDTH_ROOF = round(psutil.virtual_memory().total/(1024**3), 2)
except:
    BANDWIDTH_ROOF = round(bandwidth(num_doubles(), PHYS_CORES), 2)

# ---------------------------------------------------------------
# 3. Hand-counted FLOPs, bytes and arithmetic intensity (AI)
#    for the correlation kernel (assumes ideal data reuse).
# ---------------------------------------------------------------
# TODO: automate this process
N = M = 512
flops = N * M * (M - 1) + 7 * N * M # please populate with your own results
bytes_moved = 8 * N * M + 8 * M * M + 16 * M  # data read once, corr written once, mean/std
ARITHMETIC_INTENSITY = flops / bytes_moved


# ---------------------------------------------------------------
# 4. Roofline plot:
# ---------------------------------------------------------------

# please copy your benchmark results below:
kernels = {         
    # "<kernel_name>": <GFLOP/s from the benchmark harness>,
    "python naive": 0.004,
    "vectorization": 31.699,
}

x = np.logspace(-2, 2, 200)
plt.loglog(x, np.minimum(PEAK_COMPUTE_ROOF, BANDWIDTH_ROOF * x), label="DRAM roof")
for name, gflops in kernels.items():
    plt.plot(ARITHMETIC_INTENSITY, gflops, "o")
    plt.annotate(name, (ARITHMETIC_INTENSITY, gflops))

plt.xlabel("Arithmetic intensity (FLOP/byte)")
plt.ylabel("GFLOP/s")
plt.legend()
plt.grid(True, which="both", alpha=0.4)
plt.show()