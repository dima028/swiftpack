import os
import sys
import time
import matplotlib.pyplot as plt
from numba import njit, prange, get_num_threads, set_num_threads
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.linalg import get_blas_funcs

# Set single-threaded execution for external BLAS libraries to ensure reproducible benchmarks
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
set_num_threads(4)

# Default Matrix Dimensions & Block Sizes
N = 512
M = 512
BLOCK_SIZE = 32
BLOCK_SIZE_L2 = 128
BLOCK_SIZE_L1 = 32

#NUMBA_NUM_THREADS=8

EPS = 0.1

# ---------------------------------------------------------
# Baseline 0: Pure Python Naive Correlation
# ---------------------------------------------------------
def correlation_python_0(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    # Column means
    for j in range(m):
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

    # Column standard deviations
    for j in range(m):
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s /= float_n
        s = s ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m - 1):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            s = 0.0
            for k in range(n):
                s += data[k, i] * data[k, j]
            corr[i, j] = s
            corr[j, i] = s
    corr[m - 1, m - 1] = 1.0

# ---------------------------------------------------------
# Baseline 1: apply loop fusion & njit
# ---------------------------------------------------------
@njit
def correlation_python_simplified(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m - 1):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            s = 0.0
            for k in range(n):
                s += data[k, i] * data[k, j]
            corr[i, j] = s
            corr[j, i] = s
    corr[m - 1, m - 1] = 1.0

# ---------------------------------------------------------
# Baseline 1b: removing loop mirroring conditionals
# ---------------------------------------------------------
@njit
def correlation_python_simplified_b(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix
    for i in range(m):
        for j in range(m):
            s = 0.0
            for k in range(n):
                s += data[k, i] * data[k, j]
            corr[i, j] = s


#----------------------------------------------------------
# Baseline 2: Loop Order Permutations
# ---------------------------------------------------------

@njit
def correlation_2_ji_ji_ij_ijk(data, corr, mean, stddev): #fused ji mean and ji stddev
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

    for j in range(m):
        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m - 1):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            s = 0.0
            for k in range(n):
                s += data[k, i] * data[k, j]
            corr[i, j] = s
            corr[j, i] = s
    corr[m - 1, m - 1] = 1.0

@njit
def correlation_2_jii_ij_ijk(data, corr, mean, stddev): #fused ji mean and ji stddev
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m - 1):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            s = 0.0
            for k in range(n):
                s += data[k, i] * data[k, j]
            corr[i, j] = s
            corr[j, i] = s
    corr[m - 1, m - 1] = 1.0

@njit
def correlation_2_ij_ji_ij_ijk(data, corr, mean, stddev): #mean ij std ji
    n, m = data.shape
    float_n = float(n)

    # Column means
    mean[:] = 0.0
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] /= float_n

    # Column std devs
    for j in range(m):
            s = 0.0
            for i in range(n):
                d = data[i, j] - mean[j]
                s += d * d
            s = (s / float_n) ** 0.5
            stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m - 1):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            s = 0.0
            for k in range(n):
                s += data[k, i] * data[k, j]
            corr[i, j] = s
            corr[j, i] = s
    corr[m - 1, m - 1] = 1.0

@njit
def correlation_2_ji_ij_ij_ijk(data, corr, mean, stddev): # ji mean ij std dev
    n, m = data.shape
    float_n = float(n)

    # Column means
    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

    # Column std devs
    stddev[:] = 0.0
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m - 1):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            s = 0.0
            for k in range(n):
                s += data[k, i] * data[k, j]
            corr[i, j] = s
            corr[j, i] = s
    corr[m - 1, m - 1] = 1.0

@njit
def correlation_2_ij_ij_ij_ijk(data, corr, mean, stddev): # ij mean ij std dev not fused
    n, m = data.shape
    float_n = float(n)

    # Column means
    mean[:] = 0.0
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] /= float_n

    # Column std devs
    stddev[:] = 0.0
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m - 1):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            s = 0.0
            for k in range(n):
                s += data[k, i] * data[k, j]
            corr[i, j] = s
            corr[j, i] = s
    corr[m - 1, m - 1] = 1.0

@njit
def correlation_2_jii_ji_ijk(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for j in range(m):
        for i in range(n):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m - 1):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            s = 0.0
            for k in range(n):
                s += data[k, i] * data[k, j]
            corr[i, j] = s
            corr[j, i] = s
    corr[m - 1, m - 1] = 1.0

@njit
def correlation_2_ji_ijk(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

        # center and reduce data
        for i in range(n):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m - 1):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            s = 0.0
            for k in range(n):
                s += data[k, i] * data[k, j]
            corr[i, j] = s
            corr[j, i] = s
    corr[m - 1, m - 1] = 1.0

@njit
def correlation_2_ji_ij_ijk(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m - 1):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            s = 0.0
            for k in range(n):
                s += data[k, i] * data[k, j]
            corr[i, j] = s
            corr[j, i] = s
    corr[m - 1, m - 1] = 1.0

@njit
def correlation_2_ji_ij_ikj(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m - 1):
        corr[i, i] = 1.0

        for j in range(i + 1, m):
            corr[i, j] = 0.0

        for k in range(n):
            dki = data[k, i]
            for j in range(i + 1, m):
                corr[i, j] += dki * data[k, j]

        for j in range(i + 1, m):
            corr[j, i] = corr[i, j]

    corr[m - 1, m - 1] = 1.0

@njit
def correlation_2_ji_ij_jik(data, corr, mean, stddev):
    
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for j in range(1, m):
        for i in range(j):
            s = 0.0
            for k in range(n):
                s += data[k, i] * data[k, j]
            corr[i, j] = s
            corr[j, i] = s

    for i in range(m):
        corr[i, i] = 1.0

@njit
def correlation_2_ji_ij_jki(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    for j in range(1, m):
        for i in range(j):
            corr[i, j] = 0.0

        for k in range(n):
            dkj = data[k, j]
            for i in range(j):
                corr[i, j] += data[k, i] * dkj

        for i in range(j):
            corr[j, i] = corr[i, j]

    for i in range(m):
        corr[i, i] = 1.0

@njit
def correlation_2_ji_ij_kij(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    for i in range(m):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            corr[i, j] = 0.0

    for k in range(n):
        for i in range(m - 1):
            dki = data[k, i]
            for j in range(i + 1, m):
                corr[i, j] += dki * data[k, j]

    for i in range(m - 1):
        for j in range(i + 1, m):
            corr[j, i] = corr[i, j]

@njit
def correlation_2_ji_ij_kji(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    for i in range(m):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            corr[i, j] = 0.0

    for k in range(n):
        for j in range(1, m):
            dkj = data[k, j]
            for i in range(j):
                corr[i, j] += data[k, i] * dkj

    for i in range(m - 1):
        for j in range(i + 1, m):
            corr[j, i] = corr[i, j]

# ---------------------------------------------------------
# Baseline 3: Optimization Flags for Backend
# ---------------------------------------------------------
@njit(fastmath=True)
def correlation_opt_flags_3(data, corr, mean, stddev): #j(ii) ji kij
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for j in range(m):
        for i in range(n):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            corr[i, j] = 0.0

    for k in range(n):
        for i in range(m - 1):
            dki = data[k, i]
            for j in range(i + 1, m):
                corr[i, j] += dki * data[k, j]

    for i in range(m - 1):
        for j in range(i + 1, m):
            corr[j, i] = corr[i, j]

# ---------------------------------------------------------
# Baseline 4: Parallel Loop Versions
# ---------------------------------------------------------
@njit(parallel=False, fastmath=True)
def correlation_parallel_jii_ij_kij_4(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            corr[i, j] = 0.0

    for k in range(n):
        for i in range(m - 1):
            dki = data[k, i]
            for j in range(i + 1, m):
                corr[i, j] += dki * data[k, j]

    for i in range(m - 1):
        for j in range(i + 1, m):
            corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_Jii_ij_4(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in prange(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            corr[i, j] = 0.0

    for k in range(n):
        for i in range(m - 1):
            dki = data[k, i]
            for j in range(i + 1, m):
                corr[i, j] += dki * data[k, j]

    for i in range(m - 1):
        for j in range(i + 1, m):
            corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_jIi_ij_4(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in prange(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            corr[i, j] = 0.0

    for k in range(n):
        for i in range(m - 1):
            dki = data[k, i]
            for j in range(i + 1, m):
                corr[i, j] += dki * data[k, j]

    for i in range(m - 1):
        for j in range(i + 1, m):
            corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_jiI_ij_4(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in prange(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            corr[i, j] = 0.0

    for k in range(n):
        for i in range(m - 1):
            dki = data[k, i]
            for j in range(i + 1, m):
                corr[i, j] += dki * data[k, j]

    for i in range(m - 1):
        for j in range(i + 1, m):
            corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_jii_Ij_4(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in prange(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            corr[i, j] = 0.0

    for k in range(n):
        for i in range(m - 1):
            dki = data[k, i]
            for j in range(i + 1, m):
                corr[i, j] += dki * data[k, j]

    for i in range(m - 1):
        for j in range(i + 1, m):
            corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_jii_iJ_4(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in prange(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            corr[i, j] = 0.0

    for k in range(n):
        for i in range(m - 1):
            dki = data[k, i]
            for j in range(i + 1, m):
                corr[i, j] += dki * data[k, j]

    for i in range(m - 1):
        for j in range(i + 1, m):
            corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_Ijkijij_4(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in prange(m):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            corr[i, j] = 0.0

    for k in range(n):
        for i in range(m - 1):
            dki = data[k, i]
            for j in range(i + 1, m):
                corr[i, j] += dki * data[k, j]

    for i in range(m - 1):
        for j in range(i + 1, m):
            corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_iJkijij_4(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m):
        corr[i, i] = 1.0
        for j in prange(i + 1, m):
            corr[i, j] = 0.0

    for k in range(n):
        for i in range(m - 1):
            dki = data[k, i]
            for j in range(i + 1, m):
                corr[i, j] += dki * data[k, j]

    for i in range(m - 1):
        for j in range(i + 1, m):
            corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_ijKijij_4(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    # each thread owns a chunk of k and a private accumulator
    nchunks = get_num_threads()
    chunk = (n + nchunks - 1) // nchunks
    partial = np.zeros((nchunks, m, m))

    for c in prange(nchunks):
        for k in range(c * chunk, min((c + 1) * chunk, n)):
            for i in range(m - 1):
                dki = data[k, i]
                for j in range(i + 1, m):
                    partial[c, i, j] += dki * data[k, j]

    # Combine the private copies; each i owns row corr[i, :]
    for i in range(m):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            corr[i, j] = 0.0
        for c in range(nchunks):
            for j in range(i + 1, m):
                corr[i, j] += partial[c, i, j]

    # Mirror once every upper-triangle row is final
    for i in range(m - 1):
        for j in range(i + 1, m):
            corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_ijkIjij_4(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            corr[i, j] = 0.0

    for k in range(n):
        for i in prange(m - 1):
            dki = data[k, i]
            for j in range(i + 1, m):
                corr[i, j] += dki * data[k, j]

    for i in range(m - 1):
        for j in range(i + 1, m):
            corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_ijkiJij_4(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            corr[i, j] = 0.0

    for k in range(n):
        for i in range(m - 1):
            dki = data[k, i]
            for j in prange(i + 1, m):
                corr[i, j] += dki * data[k, j]

    for i in range(m - 1):
        for j in range(i + 1, m):
            corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_ijkijIj_4(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            corr[i, j] = 0.0

    for k in range(n):
        for i in range(m - 1):
            dki = data[k, i]
            for j in range(i + 1, m):
                corr[i, j] += dki * data[k, j]

    for i in prange(m - 1):
        for j in range(i + 1, m):
            corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_ijkijiJ_4(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in range(m):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            corr[i, j] = 0.0

    for k in range(n):
        for i in range(m - 1):
            dki = data[k, i]
            for j in range(i + 1, m):
                corr[i, j] += dki * data[k, j]

    for i in range(m - 1):
        for j in prange(i + 1, m):
            corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_jii_ij_kij_ikKIjij_4(data, corr, mean, stddev): #jii ij ijKIjij
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    # each thread owns a chunk of k and a private accumulator
    nchunks = get_num_threads()
    chunk = (n + nchunks - 1) // nchunks
    partial = np.zeros((nchunks, m, m))

    for c in prange(nchunks):
        for k in range(c * chunk, min((c + 1) * chunk, n)):
            for i in range(m - 1):
                dki = data[k, i]
                for j in range(i + 1, m):
                    partial[c, i, j] += dki * data[k, j]

    # Combine the private copies; each i owns row corr[i, :]
    for i in prange(m):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            corr[i, j] = 0.0
        for c in range(nchunks):
            for j in range(i + 1, m):
                corr[i, j] += partial[c, i, j]

    # Mirror once every upper-triangle row is final
    for i in prange(m - 1):
        for j in range(i + 1, m):
            corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_Ijkj_4(data, corr, mean, stddev): #jii ij Ijkj
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in prange(m - 1):
        corr[i, i] = 1.0

        for j in range(i + 1, m):
            corr[i, j] = 0.0

        for k in range(n):
            dki = data[k, i]
            for j in range(i + 1, m):
                corr[i, j] += dki * data[k, j]

        for j in range(i + 1, m):
            corr[j, i] = corr[i, j]

    corr[m - 1, m - 1] = 1.0

@njit(parallel=True, fastmath=True)
def correlation_parallel_IJkj_4(data, corr, mean, stddev): #jii ij IJkj
    n, m = data.shape
    float_n = float(n)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    for i in prange(m - 1):
        corr[i, i] = 1.0

        for j in prange(i + 1, m):
            corr[i, j] = 0.0

        for k in range(n):
            dki = data[k, i]
            for j in range(i + 1, m):
                corr[i, j] += dki * data[k, j]

        for j in range(i + 1, m):
            corr[j, i] = corr[i, j]

    corr[m - 1, m - 1] = 1.0

# ---------------------------------------------------------
# Baseline 5: Blocked (Tiled) Parallel I Code
# ---------------------------------------------------------
@njit(inline='always', fastmath=True)
def _block_helper(data, corr, b, bs):
    n, m = data.shape
    i0 = b * bs #starting index of row for corr
    i1 = min(i0 + bs, m) #ending index of row for corr

    # Diagonal and zero accumulators for this block's rows
    for i in range(i0, i1):
        corr[i, i] = 1.0 # diagonal cells = 1
        for j in range(i + 1, m):
            corr[i, j] = 0.0 # init cells of upper triangle to 0

    # Tiled i, k, j accumulation (upper triangle only)
    for k0 in range(0, n, bs): # tiled k
        k1 = min(k0 + bs, n) 
        for j0 in range(i0, m, bs): # tiled j; start at i0 bc upper triangle only
            j1 = min(j0 + bs, m) 
            for i in range(i0, i1): # all i (not tiled); start at i0 bc upper triangle only
                js = max(j0, i + 1) # ensures j > i so upper triangle only
                for k in range(k0, k1): #for each item in chunk
                    dki = data[k, i] #load scalar
                    for j in range(js, j1): #for each column
                        corr[i, j] += dki * data[k, j] #multiply and add (i.e. we're building the dot product)

@njit(parallel=True, fastmath=True)
def correlation_blocked_parallel_5(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    bs = BLOCK_SIZE

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs #number of blocks

    # Parallel over I blocks: since the rows are uneven as
    # we're working over a triangle; we pair block p (most work) 
    # with block nb-1-p (least work) so every iteration is ~ the same.
    for p in prange((nb + 1) // 2):
        _block_helper(data, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper(data, corr, q, bs)

    # Tiled mirror: filling in the lower triangle for matrix correctness
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for j0 in range(i0, m, bs):
            j1 = min(j0 + bs, m)
            for i in range(i0, i1):
                for j in range(max(j0, i + 1), j1):
                    corr[j, i] = corr[i, j]

# ---------------------------------------------------------
# Baseline 6: Blocked Parallel I using np.dot for Sub-blocks
# ---------------------------------------------------------
@njit(inline='always', fastmath=True)
def _block_helper_np_dot(data, corr, b, bs):
    n,m=data.shape
    i0 = b * bs
    i1 = min(i0 + bs, m)

    # Zero this block's rows from the diagonal tile rightwards
    for i in range(i0, i1):
        for j in range(i0, m):
            corr[i, j] = 0.0

    for k0 in range(0, n, bs):
        k1 = min(k0 + bs, n)

        # transposed tile as continguous array for np.dot
        # built once per k block and reused across j tiles
        a_t = np.ascontiguousarray(data[k0:k1, i0:i1].T) 

        for j0 in range(i0, m, bs): # move right across the matrix, starting at the diagonal
            j1 = min(j0 + bs, m)
            b_tile = np.ascontiguousarray(data[k0:k1, j0:j1])
            corr[i0:i1, j0:j1] += np.dot(a_t, b_tile)

@njit(parallel=True, fastmath=True)
def correlation_blocked_np_dot_6(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    bs = BLOCK_SIZE

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] -= mean[j]
            data[i, j] /= (float_n ** 0.5) * stddev[j]

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    # Parallel over I blocks, pairing heavy block p with light block nb-1-p
    for p in prange((nb + 1) // 2):
        _block_helper_np_dot(data, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_np_dot(data, corr, q, bs)

    # Tiled mirror. overwrites the stray lower-triangle cells
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

# ---------------------------------------------------------
# Baseline 7: 
# ---------------------------------------------------------
@njit(parallel=True, fastmath=True)
def correlation_hoist_7(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    scale = float_n ** 0.5 # hoisting out this calculation to save m*n operations
    bs = BLOCK_SIZE

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s / float_n

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s / float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) / (scale * stddev[j])

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    # Parallel over I blocks, pairing heavy block p with light block nb-1-p
    for p in prange((nb + 1) // 2):
        _block_helper_np_dot(data, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_np_dot(data, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

# ----
# 8 - vectorization
# ----
@njit(parallel=True, fastmath=True)
def correlation_vector_8(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

        # Parallel over I blocks, pairing heavy block p with light block nb-1-p
    for p in prange((nb + 1) // 2):
        _block_helper_np_dot(data, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_np_dot(data, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

# ------
# 9 - skip wasted iters in helper
# ------
@njit(inline='always', fastmath=True)
def _block_helper_skip_iters(data, corr, b, bs):
    n, m = data.shape
    i0 = b * bs
    i1 = min(i0 + bs, m)

    for i in range(i0, i1):
        corr[i, i] = 1.0 # set diagonal to 0
        for j in range(i + 1, m):
            corr[i, j] = 0.0

    for k0 in range(0, n, bs):
        k1 = min(k0 + bs, n)
        for j0 in range(i0, m, bs):
            j1 = min(j0 + bs, m)
            for i in range(i0, i1):
                js = max(j0, i + 1) # only perform upper triangle, then mirror
                for k in range(k0, k1):
                    dik = data[k, i]
                    for j in range(js, j1):
                        corr[i, j] += dik * data[k, j]

@njit(parallel=True, fastmath=True)
def correlation_skip_iters_9(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])
        
    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

        # Parallel over I blocks, pairing heavy block p with light block nb-1-p
    for p in prange((nb + 1) // 2):
        _block_helper_np_dot(data, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_np_dot(data, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

# --------------
# 10 - 4 x tiles
# --------------
@njit(parallel=True, fastmath=True)
def correlation_larger_tile_10(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = int(BLOCK_SIZE * 4)
    inv = np.empty(m)

# init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

        # Parallel over I blocks, pairing heavy block p with light block nb-1-p
    for p in prange((nb + 1) // 2):
        _block_helper_np_dot(data, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_np_dot(data, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

# -----
# 11 - microkernels
# -----
@njit(inline='always', fastmath=True)
def _block_helper_microkernel(data, corr, b, bs):
    n, m = data.shape
    i0 = b * bs
    i1 = min(i0 + bs, m)

    for i in range(i0, i1):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            corr[i, j] = 0.0

    for k0 in range(0, n, bs):
        k1 = min(k0 + bs, n)
        for j0 in range(i0, m, bs):
            j1 = min(j0 + bs, m)
            for ii in range(i0, i1, 4):
                for jj in range(j0, j1, 4):
                    if jj + 3 > ii:  # skip 4x4 tiles entirely on or below the diagonal #HERE IS THE CHANGE
                        c00 = 0.0; c01 = 0.0; c02 = 0.0; c03 = 0.0
                        c10 = 0.0; c11 = 0.0; c12 = 0.0; c13 = 0.0
                        c20 = 0.0; c21 = 0.0; c22 = 0.0; c23 = 0.0
                        c30 = 0.0; c31 = 0.0; c32 = 0.0; c33 = 0.0
                        for k in range(k0, k1):
                            a0 = data[k, ii];     a1 = data[k, ii + 1]
                            a2 = data[k, ii + 2]; a3 = data[k, ii + 3]
                            b0 = data[k, jj];     b1 = data[k, jj + 1]
                            b2 = data[k, jj + 2]; b3 = data[k, jj + 3]
                            c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3
                            c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3
                            c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3
                            c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3
                        corr[ii, jj] += c00
                        corr[ii, jj + 1] += c01
                        corr[ii, jj + 2] += c02
                        corr[ii, jj + 3] += c03
                        corr[ii + 1, jj] += c10
                        corr[ii + 1, jj + 1] += c11
                        corr[ii + 1, jj + 2] += c12
                        corr[ii + 1, jj + 3] += c13
                        corr[ii + 2, jj] += c20
                        corr[ii + 2, jj + 1] += c21
                        corr[ii + 2, jj + 2] += c22
                        corr[ii + 2, jj + 3] += c23
                        corr[ii + 3, jj] += c30
                        corr[ii + 3, jj + 1] += c31
                        corr[ii + 3, jj + 2] += c32
                        corr[ii + 3, jj + 3] += c33

@njit(parallel=True, fastmath=True)
def correlation_microkernel_11(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s * inv_float_n 

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s * inv_float_n) ** 0.5 
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j]) 

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] 

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

        # Parallel over I blocks, pairing heavy block p with light block nb-1-p
    for p in prange((nb + 1) // 2):
        _block_helper_microkernel(data, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_microkernel(data, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]


@njit(inline='always', fastmath=True)
def _block_helper_microkernel_b(data, corr, b, bs):
    n, m = data.shape
    i0 = b * bs
    i1 = min(i0 + bs, m)

    for i in range(i0, i1):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            corr[i, j] = 0.0

    for k0 in range(0, n, bs):
        k1 = min(k0 + bs, n)
        for j0 in range(i0, m, bs):
            j1 = min(j0 + bs, m)
            for ii in range(i0, i1, 4):
                for jj in range(j0, j1, 4):
                    c00 = 0.0; c01 = 0.0; c02 = 0.0; c03 = 0.0
                    c10 = 0.0; c11 = 0.0; c12 = 0.0; c13 = 0.0
                    c20 = 0.0; c21 = 0.0; c22 = 0.0; c23 = 0.0
                    c30 = 0.0; c31 = 0.0; c32 = 0.0; c33 = 0.0
                    for k in range(k0, k1):
                        a0 = data[k, ii];     a1 = data[k, ii + 1]
                        a2 = data[k, ii + 2]; a3 = data[k, ii + 3]
                        b0 = data[k, jj];     b1 = data[k, jj + 1]
                        b2 = data[k, jj + 2]; b3 = data[k, jj + 3]
                        c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3
                        c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3
                        c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3
                        c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3
                    corr[ii, jj] += c00
                    corr[ii, jj + 1] += c01
                    corr[ii, jj + 2] += c02
                    corr[ii, jj + 3] += c03
                    corr[ii + 1, jj] += c10
                    corr[ii + 1, jj + 1] += c11
                    corr[ii + 1, jj + 2] += c12
                    corr[ii + 1, jj + 3] += c13
                    corr[ii + 2, jj] += c20
                    corr[ii + 2, jj + 1] += c21
                    corr[ii + 2, jj + 2] += c22
                    corr[ii + 2, jj + 3] += c23
                    corr[ii + 3, jj] += c30
                    corr[ii + 3, jj + 1] += c31
                    corr[ii + 3, jj + 2] += c32
                    corr[ii + 3, jj + 3] += c33

@njit(parallel=True, fastmath=True)
def correlation_microkernel_11_b(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s * inv_float_n 

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s * inv_float_n) ** 0.5 
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j]) 

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] 

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    # Parallel over I blocks, pairing heavy block p with light block nb-1-p
    for p in prange((nb + 1) // 2):
        _block_helper_microkernel_b(data, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_microkernel_b(data, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

# -----------
# 11_d: removed single conditional; removed the corr init (alr initialized)
# -----------
@njit(inline='always', fastmath=True) #4x4
def _block_helper_microkernel_d(data, corr, b, bs):
    n, m = data.shape
    i0 = b * bs
    i1 = min(i0 + bs, m)

    for i in range(i0, i1):
        corr[i, i] = 1.0

    for k0 in range(0, n, bs):
        k1 = min(k0 + bs, n)
        for j0 in range(i0, m, bs):
            j1 = min(j0 + bs, m)
            for ii in range(i0, i1, 4):
                for jj in range(j0, j1, 4):
                    c00 = 0.0; c01 = 0.0; c02 = 0.0; c03 = 0.0
                    c10 = 0.0; c11 = 0.0; c12 = 0.0; c13 = 0.0
                    c20 = 0.0; c21 = 0.0; c22 = 0.0; c23 = 0.0
                    c30 = 0.0; c31 = 0.0; c32 = 0.0; c33 = 0.0
                    for k in range(k0, k1):
                        a0 = data[k, ii];     a1 = data[k, ii + 1]
                        a2 = data[k, ii + 2]; a3 = data[k, ii + 3]
                        b0 = data[k, jj];     b1 = data[k, jj + 1]
                        b2 = data[k, jj + 2]; b3 = data[k, jj + 3]
                        c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3
                        c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3
                        c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3
                        c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3
                    corr[ii, jj] += c00
                    corr[ii, jj + 1] += c01
                    corr[ii, jj + 2] += c02
                    corr[ii, jj + 3] += c03
                    corr[ii + 1, jj] += c10
                    corr[ii + 1, jj + 1] += c11
                    corr[ii + 1, jj + 2] += c12
                    corr[ii + 1, jj + 3] += c13
                    corr[ii + 2, jj] += c20
                    corr[ii + 2, jj + 1] += c21
                    corr[ii + 2, jj + 2] += c22
                    corr[ii + 2, jj + 3] += c23
                    corr[ii + 3, jj] += c30
                    corr[ii + 3, jj + 1] += c31
                    corr[ii + 3, jj + 2] += c32
                    corr[ii + 3, jj + 3] += c33

@njit(parallel=True, fastmath=True)
def correlation_microkernel_11_d(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s * inv_float_n 

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s * inv_float_n) ** 0.5 
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j]) 

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] 

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    # Parallel over I blocks, pairing heavy block p with light block nb-1-p
    for p in prange((nb + 1) // 2):
        _block_helper_microkernel_d(data, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_microkernel_d(data, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]


@njit(inline='always', fastmath=True) #2x2
def _block_helper_microkernel_d_3(data, corr, b, bs):
    n, m = data.shape
    i0 = b * bs
    i1 = min(i0 + bs, m)

    for i in range(i0, i1):
        corr[i, i] = 1.0

    for k0 in range(0, n, bs):
        k1 = min(k0 + bs, n)
        for j0 in range(i0, m, bs):
            j1 = min(j0 + bs, m)
            for ii in range(i0, i1, 2):
                for jj in range(j0, j1, 2):
                    c00 = 0.0; c01 = 0.0
                    c10 = 0.0; c11 = 0.0
                    for k in range(k0, k1):
                        a0 = data[k, ii];     a1 = data[k, ii + 1]
                        b0 = data[k, jj];     b1 = data[k, jj + 1]
                        c00 += a0 * b0; c01 += a0 * b1
                        c10 += a1 * b0; c11 += a1 * b1
                    corr[ii, jj] += c00
                    corr[ii, jj + 1] += c01
                    corr[ii + 1, jj] += c10
                    corr[ii + 1, jj + 1] += c11

@njit(parallel=True, fastmath=True)
def correlation_microkernel_11_d_3(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s * inv_float_n 

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s * inv_float_n) ** 0.5 
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j]) 

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] 

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    # Parallel over I blocks, pairing heavy block p with light block nb-1-p
    for p in prange((nb + 1) // 2):
        _block_helper_microkernel_d_3(data, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_microkernel_d_3(data, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]


# ------
# iterating over N x M in microkernel (not only upper triangle)
# ------
@njit(inline='always', fastmath=True)
def _block_helper_microkernel_c(data, corr, b, bs):
    n, m = data.shape
    i0 = b * bs
    i1 = min(i0 + bs, m)

    for i in range(i0, i1):
        corr[i, i] = 1.0
        for j in range(m):
            corr[i, j] = 0.0 #TODO: i think we can BLAS this (np)

    for k0 in range(0, n, bs):
        k1 = min(k0 + bs, n)
        for j0 in range(0, m, bs):
            j1 = min(j0 + bs, m)
            for ii in range(i0, i1, 4):
                for jj in range(j0, j1, 4):
                    c00 = 0.0; c01 = 0.0; c02 = 0.0; c03 = 0.0
                    c10 = 0.0; c11 = 0.0; c12 = 0.0; c13 = 0.0
                    c20 = 0.0; c21 = 0.0; c22 = 0.0; c23 = 0.0
                    c30 = 0.0; c31 = 0.0; c32 = 0.0; c33 = 0.0
                    for k in range(k0, k1):
                        a0 = data[k, ii];     a1 = data[k, ii + 1]
                        a2 = data[k, ii + 2]; a3 = data[k, ii + 3]
                        b0 = data[k, jj];     b1 = data[k, jj + 1]
                        b2 = data[k, jj + 2]; b3 = data[k, jj + 3]
                        c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3
                        c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3
                        c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3
                        c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3
                    corr[ii, jj] += c00
                    corr[ii, jj + 1] += c01
                    corr[ii, jj + 2] += c02
                    corr[ii, jj + 3] += c03
                    corr[ii + 1, jj] += c10
                    corr[ii + 1, jj + 1] += c11
                    corr[ii + 1, jj + 2] += c12
                    corr[ii + 1, jj + 3] += c13
                    corr[ii + 2, jj] += c20
                    corr[ii + 2, jj + 1] += c21
                    corr[ii + 2, jj + 2] += c22
                    corr[ii + 2, jj + 3] += c23
                    corr[ii + 3, jj] += c30
                    corr[ii + 3, jj + 1] += c31
                    corr[ii + 3, jj + 2] += c32
                    corr[ii + 3, jj + 3] += c33

@njit(parallel=True, fastmath=True)
def correlation_microkernel_11_c(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s * inv_float_n 

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s * inv_float_n) ** 0.5 
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j]) 

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] 

    # Correlation matrix
    nb = (m + bs - 1) // bs

    # Parallel over I blocks
    for p in prange((nb + 1)):
        _block_helper_microkernel_c(data, corr, p, bs)

#
# 12 - unroll mirror
#
@njit(inline='always', fastmath=True)
def _block_helper_unroll_mirror(data, corr):
    n, m = data.shape

    for i in range(0, m):
        for j in range(0, m):
            s = 0.0
            for k in range (n):
                s += data[k, i] * data[k, j]
            corr[i, j] = s
        corr[i, i] = 1.0 # set diagonal to 1

@njit(parallel=True, fastmath=True)
def correlation_unroll_mirror_12(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    for j in range(m):
        # column means
        s = 0.0
        for i in range(n):
            s += data[i, j]
        mean[j] = s * inv_float_n # multiplying vectorizes cleaner than dividing

        # column std devs
        s = 0.0
        for i in range(n):
            d = data[i, j] - mean[j]
            s += d * d
        s = (s * inv_float_n) ** 0.5 # multiplying vectorizes cleaner than dividing
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j]) # multiplying vectorizes cleaner than dividing

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix
    _block_helper_unroll_mirror(data, corr)

# -------------
# 13 - remove mirroring
# -------------
@njit(inline='always', fastmath=True)
def _block_helper_np_dot_remove_mirroring(data, corr, p, bs):
    n, m = data.shape
    i0 = p * bs
    i1 = min(i0 + bs, m)

    # Zero this block's rows
    for i in range(i0, i1):
        for j in range(m):
            corr[i, j] = 0.0

    for k0 in range(0, n, bs):
        k1 = min(k0 + bs, n)

        # transposed tile as continguous array for np.dot
        # built once per k block and reused across j tiles
        a_t = np.ascontiguousarray(data[k0:k1, i0:i1].T) 

        for j0 in range(0, m, bs): # move right across the matrix
            j1 = min(j0 + bs, m)
            b_tile = np.ascontiguousarray(data[k0:k1, j0:j1])
            corr[i0:i1, j0:j1] += np.dot(a_t, b_tile)

@njit(parallel=True, fastmath=True)
def correlation_vector_13_remove_mirroring(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    # Parallel over I blocks
    for p in prange((nb + 1)):
        _block_helper_np_dot_remove_mirroring(data, corr, p, bs)

# --------
# 14 - unroll by 4 instead of microkerneling ?
# --------
@njit(parallel=True, fastmath=True)
def correlation_unroll_2(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs
    npairs = (nb + 1) // 8

    # Parallel over groups of two (heavy, light) pairs
    for t in prange((npairs + 1)):
        p0 = 8 * t
        _block_helper_np_dot(data, corr, p0, bs)
        _block_helper_np_dot(data, corr, p0+1, bs)
        _block_helper_np_dot(data, corr, p0+2, bs)
        _block_helper_np_dot(data, corr, p0+3, bs)
        _block_helper_np_dot(data, corr, p0+4, bs)
        _block_helper_np_dot(data, corr, p0+5, bs)
        _block_helper_np_dot(data, corr, p0+6, bs)
        _block_helper_np_dot(data, corr, p0+7, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]


@njit(parallel=True, fastmath=True)
def correlation_unroll_4(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs
    unroll = nb / 4

    # Parallel over I blocks, pairing heavy block p with light block nb-1-p
    for u in prange(unroll):
        curr = u+1//2
        curr_end = nb-1-curr
        _block_helper_np_dot(data, corr, curr, bs)
        _block_helper_np_dot(data, corr, curr_end, bs)

        _block_helper_np_dot(data, corr, curr+1, bs)
        _block_helper_np_dot(data, corr, curr_end-1, bs)

        _block_helper_np_dot(data, corr, curr+2, bs)
        _block_helper_np_dot(data, corr, curr_end-2, bs)

        _block_helper_np_dot(data, corr, curr+3, bs)
        _block_helper_np_dot(data, corr, curr_end-3, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

# ------
# 15 - panelling
# ------
@njit(inline='always', fastmath=True)
def _block_helper_panel(dataT, corr, b, bs):
    m = dataT.shape[0]
    i0 = b * bs
    i1 = min(i0 + bs, m)
    corr[i0:i1, i0:] = np.dot(dataT[i0:i1], dataT[i0:].T)

@njit(parallel=True, fastmath=True)
def correlation_panel_15(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)
    
    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

# ----
# 15 - panelling without pairing panels
# ----
@njit(parallel=True, fastmath=True)
def correlation_panel_no_pairs_15a(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange(nb):
        _block_helper_panel(dataT, corr, p, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

# ------
# 16 - batch size = 8, 16, 32, 64, 128
# ------
@njit(parallel=True, fastmath=True)
def correlation_bs8_16(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = 8
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_bs16_16(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = 16
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_bs32_16(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = 32
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_bs64_16(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = 64
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_bs128_16(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = 128
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]


# -------
# 17 - parallel
# -------
@njit(parallel=True, fastmath=True)
def correlation_parallel_17_1(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in prange(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_17_2(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in prange(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_17_3(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in prange(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_17_4(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in prange(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_17_5(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in prange(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_17_6(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in prange(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_17_7(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in prange(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_17_8(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in prange(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_17_9(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in prange(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_17_14(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in prange(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in prange(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_17_17(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in prange(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in prange(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_17_18(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in prange(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in prange(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_17_47(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in prange(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in prange(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_17_48(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in prange(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in prange(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_17_78(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in prange(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in prange(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_17_147(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in prange(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in prange(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in prange(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_17_148(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in prange(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in prange(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in prange(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_17_178(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in prange(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in prange(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in prange(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_parallel_17_1478(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in prange(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in prange(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in prange(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in prange(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

# -------------
# 18 - tiled mirror passes 32x32
# -------------
@njit(parallel=True, fastmath=True)
def correlation_no_mirror_tile_18(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in prange(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Untiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for i in range(m):
        corr[i, i] = 1.0
        for j in range(m):
            corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_1D_mirror_tile_18(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in prange(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

@njit(parallel=True, fastmath=True)
def correlation_2D_mirror_tile_18(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in prange(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_panel(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_panel(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
        for j0 in range(i0, m, bs):
            j1 = min(j0 + bs, m)
            for i in range(i0, i1):
                for j in range(max(j0, i + 1), j1):
                    corr[j, i] = corr[i, j]

# ---------------
# 19 - serial corr
# ---------------
@njit(parallel=True, fastmath=True)
def correlation_serial_corr_19(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = 128
    inv = np.empty(m)

    # init mean and stddev
    for j in range(m):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(n):
        for j in range(m):
            mean[j] += data[i, j]
    for j in range(m):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(n):
        for j in range(m):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in prange(m):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (m + bs - 1) // bs
    dataT = np.ascontiguousarray(data.T)   # one pass

    for b in range(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        corr[i0:i1, i0:] = np.dot(dataT[i0:i1], dataT[i0:].T)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]

# ------
# 20 - replace n,m=data.shape with N,M ; trim helper fat
# ------
@njit(inline='always', fastmath=True)
def _block_helper_trim(dataT, corr, b, bs):
    i0 = b * bs
    i1 = min(i0 + bs, M)
    corr[i0:i1, i0:] = np.dot(dataT[i0:i1], dataT[i0:].T)

@njit(parallel=True, fastmath=True)
def correlation_trim_20(data, corr, mean, stddev):
    float_n = float(N)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(M)

    # init mean and stddev
    for j in range(M):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(N):
        for j in range(M):
            mean[j] += data[i, j]
    for j in range(M):
        mean[j] *= inv_float_n

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(N):
        for j in range(M):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(M):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(N):
        for j in range(M):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (M + bs - 1) // bs

    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange((nb + 1) // 2):
        _block_helper_trim(dataT, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper_trim(dataT, corr, q, bs)

    # Tiled mirror. This also overwrites the stray lower-triangle cells
    # that np.dot computed inside the diagonal tiles.
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, M)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, M):
                corr[j, i] = corr[i, j]

# -----
# 22 - mirroring IN helper
# -----
@njit(inline='always', fastmath=True)
def _block_helper_panel_mirror(dataT, corr, b, bs):
    i0 = b * bs
    i1 = min(i0 + bs, M)
    tmp = np.dot(dataT[i0:i1], dataT[i0:].T)     # (i1-i0) x (m-i0)
    corr[i0:i1, i0:] = tmp                       # diagonal tile + upper triangle
    corr[i1:, i0:i1] = tmp[:, i1 - i0:].T        # mirror into the lower triangle
    for i in range(i0, i1):
        corr[i, i] = 1.0

@njit(parallel=True, fastmath=True)
def correlation_mirror_in_helper_21(data, corr, mean, stddev):
    float_n = float(N)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = BLOCK_SIZE
    inv = np.empty(M)

    # init mean and stddev
    for j in range(M):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(N):
        for j in range(M):
            mean[j] += data[i, j]
    mean = np.multiply(mean, inv_float_n) # replaces for-loop w scalar multiplication

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(N):
        for j in range(M):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(M):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(N):
        for j in range(M):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (M + bs - 1) // bs
    dataT = np.ascontiguousarray(data.T)   # one pass

    # Parallel over I blocks, pairing heavy block p with light block nb-1-p
    for p in prange(nb):
        _block_helper_panel_mirror(dataT, corr, p, bs)


# -----
# 26 - tile size 16, 64
# -----

@njit(parallel=True, fastmath=True)
def correlation_panel_16_26(data, corr, mean, stddev):
    float_n = float(N)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = 16
    inv = np.empty(M)

    # init mean and stddev
    for j in range(M):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(N):
        for j in range(M):
            mean[j] += data[i, j]
    mean = np.multiply(mean, inv_float_n) # replaces for-loop w scalar multiplication

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(N):
        for j in range(M):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(M):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(N):
        for j in range(M):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (M + bs - 1) // bs
    dataT = np.ascontiguousarray(data.T)   # one pass

    # Parallel over I blocks, pairing heavy block p with light block nb-1-p
    for p in prange(nb):
        _block_helper_panel_mirror(dataT, corr, p, bs)

@njit(parallel=True, fastmath=True)
def correlation_panel_64_26(data, corr, mean, stddev):
    float_n = float(N)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = 64
    inv = np.empty(M)

    # init mean and stddev
    for j in range(M):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(N):
        for j in range(M):
            mean[j] += data[i, j]
    mean = np.multiply(mean, inv_float_n) # replaces for-loop w scalar multiplication

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(N):
        for j in range(M):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(M):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(N):
        for j in range(M):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (M + bs - 1) // bs
    dataT = np.ascontiguousarray(data.T)   # one pass

    # Parallel over I blocks, pairing heavy block p with light block nb-1-p
    for p in prange(nb):
        _block_helper_panel_mirror(dataT, corr, p, bs)

@njit(parallel=True, fastmath=True)
def correlation_panel_128_26(data, corr, mean, stddev):
    float_n = float(N)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = 128
    inv = np.empty(M)

    # init mean and stddev
    for j in range(M):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(N):
        for j in range(M):
            mean[j] += data[i, j]
    mean = np.multiply(mean, inv_float_n) # replaces for-loop w scalar multiplication

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(N):
        for j in range(M):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(M):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(N):
        for j in range(M):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (M + bs - 1) // bs
    dataT = np.ascontiguousarray(data.T)   # one pass

    # Parallel over I blocks, pairing heavy block p with light block nb-1-p
    for p in prange(nb):
        _block_helper_panel_mirror(dataT, corr, p, bs)

@njit(parallel=True, fastmath=True)
def correlation_panel_256_26(data, corr, mean, stddev):
    float_n = float(N)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = 256
    inv = np.empty(M)

    # init mean and stddev
    for j in range(M):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(N):
        for j in range(M):
            mean[j] += data[i, j]
    mean = np.multiply(mean, inv_float_n) # replaces for-loop w scalar multiplication

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(N):
        for j in range(M):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(M):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(N):
        for j in range(M):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (M + bs - 1) // bs
    dataT = np.ascontiguousarray(data.T)   # one pass

    # Parallel over I blocks, pairing heavy block p with light block nb-1-p
    for p in prange(nb):
        _block_helper_panel_mirror(dataT, corr, p, bs)

@njit(parallel=True, fastmath=True)
def correlation_panel_512_26(data, corr, mean, stddev):
    float_n = float(N)
    inv_float_n = 1 / float_n
    scale = float_n ** 0.5
    bs = 512
    inv = np.empty(M)

    # init mean and stddev
    for j in range(M):
        mean[j] = 0.0
        stddev[j] = 0.0

    # column means: accumulate row by row into mean[j]
    for i in range(N):
        for j in range(M):
            mean[j] += data[i, j]
    mean = np.multiply(mean, inv_float_n) # replaces for-loop w scalar multiplication

    # column std devs: accumulate squared deviations into stddev[j]
    for i in range(N):
        for j in range(M):
            d = data[i, j] - mean[j]
            stddev[j] += d * d
    for j in range(M):
        s = (stddev[j] * inv_float_n) ** 0.5
        stddev[j] = 1.0 if s <= EPS else s
        inv[j] = 1.0 / (scale * stddev[j])

    # Center and reduce the data
    for i in range(N):
        for j in range(M):
            data[i, j] = (data[i, j] - mean[j]) * inv[j] # multiplying vectorizes cleaner than dividing

    # Correlation matrix (upper triangle, mirrored)
    nb = (M + bs - 1) // bs
    dataT = np.ascontiguousarray(data.T)   # one pass

    # Parallel over I blocks, pairing heavy block p with light block nb-1-p
    for p in prange(nb):
        _block_helper_panel_mirror(dataT, corr, p, bs)

# -----
# 23 - microkernel
# -----
@njit(parallel=True, fastmath=True)
def _prep_pack(data, mean, stddev, P):          # P shape: (m // 4, n, 4)
    n, m = data.shape
    inv_n = 1.0 / n
    scale = n ** 0.5
    cb = 32
    inv = np.empty(m)
    for jb in prange((m + cb - 1) // cb):
        j0 = jb * cb
        j1 = min(j0 + cb, m)
        for j in range(j0, j1):
            mean[j] = 0.0
            stddev[j] = 0.0
        for i in range(n):
            for j in range(j0, j1):
                mean[j] += data[i, j]
        for j in range(j0, j1):
            mean[j] *= inv_n
        for i in range(n):
            for j in range(j0, j1):
                d = data[i, j] - mean[j]
                stddev[j] += d * d
        for j in range(j0, j1):
            s = (stddev[j] * inv_n) ** 0.5
            stddev[j] = 1.0 if s <= EPS else s
            inv[j] = 1.0 / (scale * stddev[j])
        for i in range(n):
            for j in range(j0, j1):
                P[j >> 2, i, j & 3] = (data[i, j] - mean[j]) * inv[j]


@njit(inline='always', fastmath=True)
def _tile_row(P, corr, I):
    m4, n, _ = P.shape
    i = 4 * I
    for J in range(I, m4):
        j = 4 * J
        c00 = 0.0; c01 = 0.0; c02 = 0.0; c03 = 0.0
        c10 = 0.0; c11 = 0.0; c12 = 0.0; c13 = 0.0
        c20 = 0.0; c21 = 0.0; c22 = 0.0; c23 = 0.0
        c30 = 0.0; c31 = 0.0; c32 = 0.0; c33 = 0.0
        for k in range(n):
            a0 = P[I, k, 0]; a1 = P[I, k, 1]; a2 = P[I, k, 2]; a3 = P[I, k, 3]
            b0 = P[J, k, 0]; b1 = P[J, k, 1]; b2 = P[J, k, 2]; b3 = P[J, k, 3]
            c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3
            c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3
            c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3
            c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3
        if J == I:   # diagonal tile: diagonal = 1, strict upper cells mirrored
            corr[i, i] = 1.0; corr[i + 1, i + 1] = 1.0
            corr[i + 2, i + 2] = 1.0; corr[i + 3, i + 3] = 1.0
            corr[i, i + 1] = c01; corr[i + 1, i] = c01
            corr[i, i + 2] = c02; corr[i + 2, i] = c02
            corr[i, i + 3] = c03; corr[i + 3, i] = c03
            corr[i + 1, i + 2] = c12; corr[i + 2, i + 1] = c12
            corr[i + 1, i + 3] = c13; corr[i + 3, i + 1] = c13
            corr[i + 2, i + 3] = c23; corr[i + 3, i + 2] = c23
        else:        # tile fully above the diagonal: write all 16 and their mirrors
            corr[i, j] = c00;         corr[j, i] = c00
            corr[i, j + 1] = c01;     corr[j + 1, i] = c01
            corr[i, j + 2] = c02;     corr[j + 2, i] = c02
            corr[i, j + 3] = c03;     corr[j + 3, i] = c03
            corr[i + 1, j] = c10;     corr[j, i + 1] = c10
            corr[i + 1, j + 1] = c11; corr[j + 1, i + 1] = c11
            corr[i + 1, j + 2] = c12; corr[j + 2, i + 1] = c12
            corr[i + 1, j + 3] = c13; corr[j + 3, i + 1] = c13
            corr[i + 2, j] = c20;     corr[j, i + 2] = c20
            corr[i + 2, j + 1] = c21; corr[j + 1, i + 2] = c21
            corr[i + 2, j + 2] = c22; corr[j + 2, i + 2] = c22
            corr[i + 2, j + 3] = c23; corr[j + 3, i + 2] = c23
            corr[i + 3, j] = c30;     corr[j, i + 3] = c30
            corr[i + 3, j + 1] = c31; corr[j + 1, i + 3] = c31
            corr[i + 3, j + 2] = c32; corr[j + 2, i + 3] = c32
            corr[i + 3, j + 3] = c33; corr[j + 3, i + 3] = c33


@njit(parallel=True, fastmath=True)
def correlation_microkernel_23(data, corr, mean, stddev):
    n, m = data.shape                      # m must be a multiple of 4
    P = np.empty((m // 4, n, 4))
    _prep_pack(data, mean, stddev, P)
    m4 = m // 4
    for t in prange((m4 + 1) // 2):        # pair a long tile row with a short one
        _tile_row(P, corr, t)
        q = m4 - 1 - t
        if q != t:
            _tile_row(P, corr, q)

baseline_functions = [
    ("1_simplified", correlation_python_simplified),
    ("2_order_1and2_ji_ji", correlation_2_ji_ji_ij_ijk),
    ("2_order_1and2_jii", correlation_2_jii_ij_ijk),
    ("2_order_1and2_ij_ji", correlation_2_ij_ji_ij_ijk),
    ("2_order_1and2_ji_ij", correlation_2_ji_ij_ij_ijk),
    ("2_order_1and2_ij_ij", correlation_2_ij_ij_ij_ijk),
    ("2_order_3_ij", correlation_2_jii_ij_ijk),
    ("2_order_3_ji", correlation_2_jii_ji_ijk),
    ("2_order_1and2and3_jiii", correlation_2_ji_ijk),
    ("2_order_4_ijk", correlation_2_ji_ij_ijk),
    ("2_order_4_ikj", correlation_2_ji_ij_ikj),
    ("2_order_4_jik", correlation_2_ji_ij_jik),
    ("2_order_4_jki", correlation_2_ji_ij_jki),
    ("2_order_4_kij", correlation_2_ji_ij_kij),
    ("2_order_4_kji", correlation_2_ji_ij_kji),
    ("3_fastmath", correlation_opt_flags_3),
    ("4_parallel_jii_ij_ijkijij", correlation_parallel_jii_ij_kij_4),
    ("4_parallel_Jii_ij_ijkijij", correlation_parallel_Jii_ij_4),
    ("4_parallel_jIi_ij_ijkijij", correlation_parallel_jIi_ij_4),
    ("4_parallel_jiI_ij_ijkijij", correlation_parallel_jiI_ij_4),
    ("4_parallel_jii_Ij_ijkijij", correlation_parallel_jii_Ij_4),
    ("4_parallel_jii_iJ_ijkijij", correlation_parallel_jii_iJ_4),
    ("4_parallel_jii_ij_Ijkijij", correlation_parallel_Ijkijij_4),
    ("4_parallel_jii_ij_iJkijij", correlation_parallel_iJkijij_4),
    ("4_parallel_jii_ij_ijKijij", correlation_parallel_ijKijij_4),
    ("4_parallel_jii_ij_ijkIjij", correlation_parallel_ijkIjij_4),
    ("4_parallel_jii_ij_ijkiJij", correlation_parallel_ijkiJij_4),
    ("4_parallel_jii_ij_ijkijIj", correlation_parallel_ijkijIj_4),
    ("4_parallel_jii_ij_ijkijiJ", correlation_parallel_ijkijiJ_4),
    ("4_parallel_jii_ij_ijKIjij", correlation_parallel_jii_ij_kij_ikKIjij_4),
    ("4_parallel_jii_ij_Ijkj", correlation_parallel_Ijkj_4),
    ("4_parallel_jii_ij_IJkj", correlation_parallel_IJkj_4),
    ("5_blocked_parallel", correlation_blocked_parallel_5),
    ("6_blocked_np_dot", correlation_blocked_np_dot_6),
    ("7_hoist", correlation_hoist_7),
    ("8_vectorization", correlation_vector_8),
    ("9_panelling", correlation_panel_15),
    ("10_microkernel_4x4_no_mirror", correlation_microkernel_11_c),
    ("10_microkernel_4x4", correlation_microkernel_11_d),
    ("10_microkernel_2x2", correlation_microkernel_11_d_3),
    ("11_no_mirror_tile", correlation_no_mirror_tile_18),
    ("11_1D_mirror_tile", correlation_1D_mirror_tile_18),
    ("11_2D_mirror_tile", correlation_2D_mirror_tile_18),
    ("12_panel_helper", correlation_panel_no_pairs_15a),
    ("13_trim", correlation_trim_20),
    ("14_mirror_in_helper", correlation_mirror_in_helper_21),
    ("15_panel_16", correlation_panel_16_26),
    ("15_panel_32", correlation_mirror_in_helper_21),
    ("15_panel_64", correlation_panel_64_26),
    ("15_panel_128", correlation_panel_128_26),
    ("15_panel_256", correlation_panel_256_26),
    ("15_panel_512", correlation_panel_512_26),

]

baseline_functions_1 = [
    #("a", correlation_python_simplified),
    #("b", correlation_python_simplified_b),
    #("vectorizing", correlation_vector_8),
    #("13_remove_mirroring", correlation_vector_13_remove_mirroring),
    #("a: 11_microkernel", correlation_microkernel_11),
    #("b: remove single conditional, 4x4", correlation_microkernel_11_b),
    #("c: remove mirroring, 4x4", correlation_microkernel_11_c),
    #("d: remove init to 0; 4x4", correlation_microkernel_11_d),
    #("d: remove init to 0; 2x2", correlation_microkernel_11_d_3),
    #("unroll 2", correlation_unroll_2),
    #("unroll 4", correlation_unroll_4),
    #("panel", correlation_panel_15),
    #("panel no pair", correlation_panel_no_pairs_15a),
    #("bs128", correlation_bs16_16),
    #("p1", correlation_parallel_17_1),
    #("p2", correlation_parallel_17_2),
    #("p3", correlation_parallel_17_3),
    #("p4", correlation_parallel_17_4),
    #("p5", correlation_parallel_17_5),
    #("p6", correlation_parallel_17_6),
    #("p7", correlation_parallel_17_7),
    #("p8", correlation_parallel_17_8),
    #("p9", correlation_parallel_17_9),
    #("p14", correlation_parallel_17_14),
    #("p17", correlation_parallel_17_17),
    #("p18", correlation_parallel_17_18),
    #("p47", correlation_parallel_17_47),
    #("p48", correlation_parallel_17_48),
    #("p78", correlation_parallel_17_78),
    #("p147", correlation_parallel_17_147),
    #("p148", correlation_parallel_17_148),
    #("p178", correlation_parallel_17_178),
    #("p1478", correlation_parallel_17_1478),
    #("bs8", correlation_bs8_16),
    #("bs16", correlation_bs16_16),
    #("bs32", correlation_bs32_16),
    #("bs64", correlation_bs64_16),
    #("bs128", correlation_bs128_16),

    #("trim", correlation_trim_20),
    #("microkernel", correlation_microkernel_23),
    ("panel 16", correlation_panel_16_26),
    ("panel 32", correlation_mirror_in_helper_21),
    ("panel 64", correlation_panel_64_26),
    ("panel 128", correlation_panel_128_26),
    ("panel 256", correlation_panel_256_26),
    ("panel 512", correlation_panel_512_26),

    #("control", correlation_1D_mirror_tile_18),
    #("serial corr", correlation_serial_corr_19)
    
]

# ---------------------------------------------------------
# Execution & Benchmarking Routine
# ---------------------------------------------------------
def run_benchmark(matrix_size=512):
    global N
    N = matrix_size
    M = N  # matrix dimensions. assume square matrix

    np.random.seed(42)
    data = np.random.randn(N, M).astype(np.float64)

    # Compute ground truth reference solution for correctness verification
    corr_expected = np.corrcoef(data, rowvar=False)  # shape (M, M)

    def count_flops(n, m):
        return n * m * (m - 1) + 7.0 * n * m

    total_flops = count_flops(N, M)

    def check(corr, expected):
        return np.allclose(corr, expected, rtol=1e-5, atol=1e-5)

    def measure(fn, warmup=True, reps=9):
        corr = np.zeros((M, M), dtype=np.float64)
        mean = np.zeros(M, dtype=np.float64)
        stddev = np.zeros(M, dtype=np.float64)

        # Kernel mutates `data`, so every call gets a fresh copy.
        if warmup:
            with threadpool_limits(limits=1, user_api="blas"): 
                fn(data.copy(), corr, mean, stddev)

        # Correctness check
        corr.fill(0.0)
        fn(data.copy(), corr, mean, stddev)
        is_correct = check(corr, corr_expected)

        total = 0.0
        for _ in range(reps):
            d = data.copy()
            corr.fill(0.0)
            t0 = time.perf_counter()
            fn(d, corr, mean, stddev)
            total += time.perf_counter() - t0
        elapsed = total / reps
        gflops = (total_flops / elapsed) / 1e9
        return gflops, elapsed, is_correct

    results = []

    # 0. Pure Python (Run on a smaller dimension if N is large to prevent lockups)
    N_py = min(N, 128)
    M_py = N_py
    data_py = data[:N_py, :M_py].copy()
    corr_py_expected = np.corrcoef(data_py, rowvar=False)
    corr_py = np.zeros((M_py, M_py), dtype=np.float64)
    mean_py = np.zeros(M_py, dtype=np.float64)
    stddev_py = np.zeros(M_py, dtype=np.float64)

    t0 = time.perf_counter()
    correlation_python_0(data_py, corr_py, mean_py, stddev_py)
    py_elapsed = time.perf_counter() - t0
    py_gflops = (count_flops(N_py, M_py) / py_elapsed) / 1e9
    py_correct = check(corr_py, corr_py_expected)

    results.append(("0_python_naive", py_gflops, py_elapsed, py_correct))

    # Baseline functions list
    functions = baseline_functions

    for name, fn in functions:
        gflops, elapsed, is_correct = measure(fn)
        results.append((name, gflops, elapsed, is_correct))

    #print("num threads ", get_num_threads())
    #print("cpu cores ", os.cpu_count())

    return results
# ---------------------------------------------------------
# Formatting and Output Execution
# ---------------------------------------------------------
if __name__ == "__main__":
    # Get user input for matrix dimension N
    if len(sys.argv) > 1:
        try:
            N_input = int(sys.argv[1])
        except ValueError:
            N_input = 512
    else:
        N_input = 512

    print(f"\nRunning Matrix Multiplication Benchmarks for Matrix Size {N_input}x{N_input}...\n")
    benchmark_data = run_benchmark(N_input)

    py_elapsed = benchmark_data[0][2]  # Reference execution time for pure Python naive

    # Table Header Formatting
    header = f"| {'Baseline Implementation':<33} | {'GFLOP/s':<10} | {'Abs Speedup':<12} | {'Rel Speedup':<12} | {'Correct':<8} |"
    divider = "-" * len(header)

    print(divider)
    print(header)
    print(divider)

    prev_elapsed = None

    for name, gflops, elapsed, is_correct in benchmark_data:
        abs_speedup = py_elapsed / elapsed
        rel_speedup = (prev_elapsed / elapsed) if prev_elapsed is not None else 1.0
        status = "PASS" if is_correct else "FAIL"

        print(f"| {name:<33} | {gflops:10.3f} | {abs_speedup:12.2f}x | {rel_speedup:12.2f}x | {status:<8} |")
        prev_elapsed = elapsed

    print(divider)

    # Plotting Output
    names = [row[0] for row in benchmark_data]
    gflops_vals = [row[1] for row in benchmark_data]

    plt.figure(figsize=(16, 6))
    bars = plt.bar(names, gflops_vals, color="skyblue", edgecolor="navy")

    for bar in bars:
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + (0.02 * max(gflops_vals)),
            f"{yval:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.ylabel("GFLOP/s (Higher is better)")
    plt.title(f"Numba Matrix Multiplication Benchmark Performance (N={N_input})")
    plt.xticks(rotation=45, ha="right")
    plt.yscale("log")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.show()