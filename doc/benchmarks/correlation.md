# Correlation example

Correlation computation measures how strongly two variables move together, as a number between -1 and 1. Essentially the _correlation_ between two variables.

Correlation can be defined as:
- +1: they rise and fall together in perfect lockstep (linear relationship).
- 0: no linear relationship.
- -1: when one rises, the other falls in perfect lockstep.

![Positively correlated, negatively correlated, and uncorrelated variables](../images/correlation_types.png)

In our example today we are looking at a table with 512 columns (i.e. variables). Classic implementation of correlation in python would require that we compare every column with every other column and fill a 512 x 512 grid. Each cell holds the correlation between two variables. The diagonal is always 1, because a variable would always perfectly match itself. The grid is a mirror image of itself across the diagonal, because “A vs B” is going to have the same correlation value as “B vs A”.

For example, with 3 variables (height, weight and BMI) measured for 6 patients, the input is a 3 x 6 table of values and the output is a 3 x 3 matrix of correlations, symmetric across the diagonal:

![Sample patients with height, weight, and BMI labelled](../images/correlation_inputs_outputs.png)
![Example input table and output correlation matrix](../images/correlation_inputs_outputs_2.png)

## Code optimization

In the code implementation we:
- calculate mean: to know what the "average" is across all variables so we have a benchmark to compare variables against one another with
- center data: centers the data around 0 by subtracting the mean from each of the values
- calculate standard deviation and scale data: work together to adjust the scores to be between +1 and -1
- iterate over the correlation matrix: compare each pair and assign a score

The optimization story behind `benchmarks/corr_bench.py` follows the same
workflow as GEMM: start with a
slow reference kernel, then progressively improve locality, backend
compilation, and parallelism until the
execution pattern matches the hardware more closely.

The kernel computes the correlation matrix of an `N x M` data matrix
(`N` samples, `M` variables). It has four stages: column means, column
standard deviations, centering and scaling of the data, and the `M x M`
correlation matrix itself. The last stage costs about `N*M^2/2`
multiply-adds and dominates the runtime; the first three are `O(N*M)`.
Only the upper triangle is computed and then mirrored into the lower
triangle.

The five stages of the kernel and their FLOP counts are shown below. For N = M = 512 one call to the kernel is about 136 MFLOP.

![The kernel: stages and FLOP counts](../images/kernel_flops.png)

#### Hardware note
All GFLOP/s numbers below are for N = M = 512 on the Dell Inspiron 5482 (Core i7-8565U, 4 cores, theoretical peak of 115.2 GFLOP/s). One call to the kernel is about 136 MFLOP (N*M*(M-1) + 7*N*M), so 1 GFLOP/s corresponds to roughly 136 ms per call.

#### Gold standard reference point: Intel MKL

Before optimizing, we need a goal to measure against. The Intel Math Kernel Library (MKL) gives us a highly tuned implementation of the same computation.

The crux of the correlation kernel is a matrix multiplication of the transposed data with the data itself. NumPy does not run this itself, it hands it to a BLAS library, so for the reference measurement a separate conda environment was set up where NumPy calls MKL instead. The number of threads (1 or 4) was set with the threadpoolctl library.

- MKL, 1 thread: 5.63 ms or 23.8  GFLOP/s
- MKL, 4 threads: 3.66 ms or 36.6 GFLOP/s

Please note that this is not a fair 1:1 comparison to the whole correlation kernel described in the rest of this markdown and implemented in the code as MKL only computes the _correlation matrix_ stage, it does not include the mean, standard deviation, centering and scaling.

### 0- naive baseline

The simplest implementation is the direct loop nest:

```python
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
```

This version is easy to verify and matches the mathematical definition,
but it is dominated by Python-level
loop overhead and poor memory access patterns. Every `data[k, i]` creates a
NumPy scalar object, so it is orders of magnitude slower than optimized
numerical kernels. The benchmark runs it on a smaller problem size (matrix dimension N = 512) so it finishes quickly.

The reference result is `np.corrcoef(data, rowvar=False)`. Note that the
kernel normalizes `data` in place, so the benchmark passes a fresh copy on
every call.

Timing each stage of the naive version shows that the correlation matrix stage dominates the runtime, and it dominates even more as the matrix grows from 512 x 512 to 2048 x 2048:

<table>
  <thead>
    <tr>
      <th rowspan="2">Matrix Size</th>
      <th colspan="2">Mean & Standard Deviation</th>
      <th colspan="2">Center & Reduce</th>
      <th colspan="2">Correlation Matrix</th>
    </tr>
    <tr>
      <th>runtime</th>
      <th>% of kernel runtime</th>
      <th>runtime</th>
      <th>% of kernel runtime</th>
      <th>runtime</th>
      <th>% of kernel runtime</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>512 x 512</td>
      <td>0.926 ms</td>
      <td>0.5 %</td>
      <td>0.267 ms</td>
      <td>0.1 %</td>
      <td>178.875 ms</td>
      <td>99.3 %</td>
    </tr>
    <tr>
      <td>2048 x 2048</td>
      <td>70.030 ms</td>
      <td>0.1 %</td>
      <td>7.031 ms</td>
      <td>0.0 %</td>
      <td>77,647.196 ms</td>
      <td>99.9 %</td>
    </tr>
  </tbody>
</table>


### 1- loop fusion, njit

The first major improvement is to move the computation into Numba
JIT code by using the `@njit` decorator:

```python
@njit
def correlation_numba_1(data, corr, mean, stddev):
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
```

Numba compiles the loop nest to machine code, eliminating much of the
Python overhead. The algorithm is still
the same, but the kernel now runs efficiently on the CPU. This is the
point at which we see a jump in
throughput without changing the mathematical structure.

### 2- loop order permutations

The next optimization is loop reordering. The naive correlation nest uses
`i, j, k` order; the benchmark also compares
the other permutations of the nest (`i, k, j`, `j, i, k`, `j, k, i`,
`k, i, j`, `k, j, i`) and the `i, j` versus `j, i` order of the
mean, standard deviation, and center and reduce data passes.

Due to the variations in runtime results across runs, the average GFLOPS over 5 runs was taken for each of the loop exchange permutations. 

The following table highlights the average GFLOPS for permutations across the first two loops: mean and standard deviation calculations:

| Permutation name     | Mean | Std dev | Combined? | GFLOPS |
| -------------------- |------|---------|-----------| ------ |
| 2_order_1and2_jii    | ji   | ji      | Y         | 0.6604 |
| 2_order_1and2_ij_ji  | ij   | ji      | N/A       | 0.6132 |
| 2_order_1and2_ji_ij  | ji   | ij      | N/A       | 0.6464 |
| 2_order_1and2_ij_ij  | ij   | ij      | N         | 0.6138 |

It was found that *2_order_1and2_jii* performs the best of all the permutations of the first two loops. With respect to the third loop (i.e. center and reduce data), the same analysis was performed in order to evaluate performance between permutations:

| Permutation name     | Cntr+red | Combined? | run 1 | run 2 | run 3 | run 4 | run 5 | avg |
| -------------------- |----------|-----------| ----- | ----- | ----- | ----- | ----- | ----- |
|2_order_3_ij          | ij       | N/A       | 0.497 | 0.566 | 0.597 | 0.550 | 0.577 | 0.5574
|2_order_3_ji          | ji       | N         | 0.554 | 0.580 | 0.521 | 0.576 | 0.585 | 0.5632
|2_order_1and2and3_jiii| ji       | Y         | 0.530 | 0.505 | 0.541 | 0.582 | 0.599 | 0.5514

It was found that *2_order_3_ji* was the most efficient of the permutations 40% of the time and it had the highest average GFLOPS of the permutations of the last loop. With respect to the fourth and final loop (i.e. the correlation matrix), the same analysis was performed in order to evaluate performance between permutations. For brevity, only data from the top 2 performing permutations will be included:

| Permutation   | Corr mtx | run 1 | run 2 | run 3 | run 4 | run 5 | avg    |
| ------------- |----------|-------|-------|-------|-------|-------| ------ |
| 2_order_4_ikj | ikj      | 1.302 | 1.250 | 1.079 | 1.082 | 1.221 | 1.1868 |
| 2_order_4_kij | kij      | 1.212 | 1.287 | 1.292 | 1.244 | 1.315 | 1.2700 |

It was found that kij outperforms ikj 80% of the time, and has a better overall GFLOPS score. 

Thus, the permutations selected were:
- mean: ji
- standard deviation: ji (j in std dev combined with the j in mean)
- center & reduce: ji
- correlation matrix: kij

```python
def correlation_opt_flags_2(data, corr, mean, stddev): #j(ii) ji kij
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
```

The benefit comes from locality and reuse. With the `i, k, j` order, the
inner `j` loop reads `data[k, j]` and updates `corr[i, j]`
contiguously, and `data[k, i]` is hoisted out of the loop. In the
`i, j, k` order the inner `k` loop strides down two columns of `data`.
The price is that the accumulator moves from a register into `corr`,
so each `corr[i, j]` must be zeroed first and the mirror into
`corr[j, i]` has to wait until the `k` loop finishes.

The mean and standard deviation passes follow the same rule: with `i`
outer and `j` inner the accesses are contiguous, but the sums
accumulate into `mean[j]` and `stddev[j]`, and the two passes can no longer
be fused because every mean must be final before any deviation is computed.

As a general rule, loop order matters because the innermost loop
determines the stride pattern of memory
access. Reordering loops is often the simplest way to improve a
cache-friendly kernel.

### 3- compiler flag: fastmath

Once the loop nest is structurally good, the next step is to let the
backend aggressively optimize it:

```python
@njit(fastmath=True)
def correlation_opt_flags_3(data, corr, mean, stddev):
    # same body as above
    ...
```

`fastmath=True` enables mathematically aggressive optimizations such as
reassociation and vectorization-friendly
transformations. These can increase throughput for floating-point
kernels, especially when the code is
numerically well-behaved.

Like with the @njit decorator optimization, fastmath does not change the algorithm itself; rather it changes how the
compiler transforms and interprets the kernel.

### 4- parallelism

A high-level parallelism improvement is to parallelize the outer loop of the correlation nest with `prange`:

| Permutation name          | run 1 | run 2 | run 3 | run 4 | run 5 | avg   |
|---------------------------|-------|-------|-------|-------|-------|-------|
| 5_parallel_jii_ij_ijkijij | 1.308 | 1.418 | 1.521 | 1.764 | 1.843 | 1.571 |
| 5_parallel_jii_ij_ijKijij | 1.392 | 1.995 | 2.195 | 2.324 | 2.141 | 2.009 |
| 5_parallel_jii_ij_ijkIjij | 1.408 | 1.419 | 2.055 | 2.041 | 2.076 | 1.800 |
| 5_parallel_jii_ij_ijKIjij | 1.632 | 2.007 | 2.499 | 1.960 | 2.151 | 2.050 |
| 5_parallel_jii_ij_Ijkj    | 1.667 | 1.627 | 2.583 | 2.294 | 2.237 | 2.082 |
| 5_parallel_jii_ij_IJkj    | 1.547 | 1.602 | 2.840 | 2.431 | 2.295 | 2.143 |

It was found that "IJkj" (permutation IJK, iterating over i and j in parallel) outperforms the rest of the parallelisms 60% of the time, and has the highest average GFLOPS score. This is because while the KIJ permutation outperformed IJK, as seen during the permutations round of optimization; the overhead cost to set up the chunks in order to prevent race conditions and allow k to run in parallel is very expensive. Conversely, the simple IKJ order performs very well in parallel when iterating over i in parallel, beating the KIJ configuration.Therefore, we're going to overrule the previous permutation choice and update out loop order selection to ikj, iterating over i and j in parallel

```python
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
```

### 5- tiling parallel

The next optimization is loop tiling. Instead of processing the entire matrix in one pass, we work on sub-blocks that fit better into cache. Here, we use a helper function to maintain code readability and SRP , but we use the annotation inline='always' to indicate to the compiler that this helper function should actually be treated as inline code rather than a separate function, in order to keep excess overhead costs low. We use a tile size of 32 as it fits in L1, and is a factor of 512 producing 16 blocks which can distribute the work across 4 cores. We also experimented with a tile-size of 16, 64, and 128 but ultimately 32 proved to be the best fit. This may be as larger tiles produce fewer tiles and consequently uneven work load across cores, and smaller tiles have to pay more overhead to set up more tiles, while benefitting from less data reuse per tile.

``` python
@njit(inline='always', fastmath=True)
def _block_helper(data, corr, b, bs):
    n, m = data.shape
    i0 = b * bs
    i1 = min(i0 + bs, m)

    # Diagonal and zero accumulators for this block's rows
    for i in range(i0, i1):
        corr[i, i] = 1.0
        for j in range(i + 1, m):
            corr[i, j] = 0.0

    # Tiled i, k, j accumulation (upper triangle only)
    for k0 in range(0, n, bs):
        k1 = min(k0 + bs, n)
        for j0 in range(i0, m, bs):
            j1 = min(j0 + bs, m)
            for i in range(i0, i1):
                js = max(j0, i + 1)
                for k in range(k0, k1):
                    dki = data[k, i]
                    for j in range(js, j1):
                        corr[i, j] += dki * data[k, j]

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
    nb = (m + bs - 1) // bs

    # Parallel over I blocks. Pair block p (most work) with block nb-1-p
    # (least work) so every iteration costs about the same.
    for p in prange((nb + 1) // 2):
        _block_helper(data, corr, p, bs)
        q = nb - 1 - p
        if q != p:
            _block_helper(data, corr, q, bs)

    # Tiled mirror: thread b writes only columns i0..i1 of the lower triangle
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for j0 in range(i0, m, bs):
            j1 = min(j0 + bs, m)
            for i in range(i0, i1):
                for j in range(max(j0, i + 1), j1):
                    corr[j, i] = corr[i, j]
```

The key idea is to split the computation into tiles of size
`BLOCK_SIZE`, so each tile of `data` and `corr`
fits in cache instead of streaming huge sections of the matrices through
memory. Because only the upper triangle is needed, the `j` tiles start at
the diagonal tile and the diagonal tile is trimmed so only `j > i` is
touched.

Tiling splits the upper triangle into tiles, and block pairing balances the work across the cores:

![Tiling and block pairing](../images/correlation_tiling.png)

The correlation matrix stage takes almost 50% less time after tiling, which makes sense as we're essentially cutting the work in half by only processing the upper triangle, as well as adding a new (almost negligible) mirror stage:

<table>
  <thead>
    <tr>
      <th rowspan="2">Matrix Size</th>
      <th colspan="2">Mean & Standard Deviation</th>
      <th colspan="2">Center & Reduce</th>
      <th colspan="2">Correlation Matrix</th>
      <th colspan="2">Mirror</th>
    </tr>
    <tr>
      <th>runtime</th>
      <th>% of kernel runtime</th>
      <th>runtime</th>
      <th>% of kernel runtime</th>
      <th>runtime</th>
      <th>% of kernel runtime</th>
      <th>runtime</th>
      <th>% of kernel runtime</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Before</td>
      <td>1.474 ms</td>
      <td>2.9 %</td>
      <td>0.575 ms</td>
      <td>1.1 %</td>
      <td>48.983 ms</td>
      <td>96.0 %</td>
      <td>n/a</td>
      <td>n/a</td>
    </tr>
    <tr>
      <td>After</td>
      <td>1.498 ms</td>
      <td>5.0 %</td>
      <td>0.649 ms</td>
      <td>2.1 %</td>
      <td>27.835 ms</td>
      <td>92.1 %</td>
      <td>0.237 ms</td>
      <td>0.8 %</td>
    </tr>
  </tbody>
</table>

The benchmark also explores blocked variants that use `np.dot` on
sub-blocks, with `np.ascontiguousarray` copies of the tiles
(`data[k0:k1, i0:i1].T` and `data[k0:k1, j0:j1]`). These are
closer to a high-performance BLAS-style kernel, but each tile allocates a
result and two copies, so they only pay off when the tile is large enough as they are quite expensive to set-up.

### 6- blocking np dot

The next optimization keeps a small tile of `corr` in scalar accumulators
for the whole `k` loop, so `corr` is not loaded and stored on every
iteration. This is implemented in the helper function:

```python
@njit(inline='always', fastmath=True)
def _block_helper_np_dot(data, corr, b, bs):
    n, m = data.shape
    i0 = b * bs
    i1 = min(i0 + bs, m)

    # Zero this block's rows from the diagonal tile rightwards
    for i in range(i0, i1):
        for j in range(i0, m):
            corr[i, j] = 0.0

    for k0 in range(0, n, bs):
        k1 = min(k0 + bs, n)

        # Contiguous transposed tile, built once per k block and reused across j tiles
        a_t = np.ascontiguousarray(data[k0:k1, i0:i1].T)

        for j0 in range(i0, m, bs):
            j1 = min(j0 + bs, m)
            b_tile = np.ascontiguousarray(data[k0:k1, j0:j1])
            corr[i0:i1, j0:j1] += np.dot(a_t, b_tile)
```

Holding 16 independent accumulators hides floating-point latency, removes
the per-iteration store to `corr` (which is also an aliasing barrier that
limits vectorization), and gives the compiler fixed trip counts to unroll.


### 7- hoist

Hoisting moves a simple arithmetic operation out of a loop. In the center and reduce stage, `float_n ** 0.5` was recomputed for every element of the `N x M` matrix, even though it never changes:

```python
@njit(parallel=True, fastmath=True)
def correlation_hoist_7(data, corr, mean, stddev):
    n, m = data.shape
    float_n = float(n)
    scale = float_n ** 0.5 # hoisted out of the center and reduce loop, saves m*n operations
    bs = BLOCK_SIZE

    ...

    # Center and reduce the data
    for i in range(n):
        for j in range(m):
            data[i, j] = (data[i, j] - mean[j]) / (scale * stddev[j])
    ...
```

The improvement is marginal: 20.2 GFLOP/s, up from 19.5.

### 8- vectorization-friendly code for the compiler

The next step is writing code that can be better vectorized by the compiler. Two observations guide this step:

- Data access is optimized when the innermost loop walks along a row (when the data is stored row-wise).
- Division is an expensive operation due to the complexity of the hardware (compared to multiplication).

To address the first point, we reorder the mean and standard deviation loops back to `ij` order from `ji` so that the inner loop is contiguous. The per-column sums accumulate into `mean[j]` and `stddev[j]`, which means the two passes can no longer be fused. The number of divisions is also reduced: the scale factor `1 / (sqrt(N) * stddev[j])` is computed once per column into `inv[j]`, and the center and reduce stage multiplies by it instead of dividing for each of the `N*M` elements.

```python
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

    # Correlation matrix: same blocked np.dot as before
    ...
```

This is the best result on the ladder: 31.7 GFLOP/s, which is 87% of the 4-thread MKL result (36.6 GFLOP/s). However, when keeping in mind that the MKL result accounts only for the correlation matrix stage, and not all the stages that our vectorization kernel implements in correlation, this comparison becomes purely anecdotal and less impressive. Thus for ease of comparison, we wrote a separate script to split up the stages and time their executions and saw that the correlation matrix stage alone in the vectorization kernel took 4.57 ms to run, compared to MKL's 3.66 ms, which makes it 80% as fast as Intel's MKL implementation.

The runtime distribution across stages at this point:

<table>
  <thead>
    <tr>
      <th rowspan="2">Matrix Size</th>
      <th colspan="2">Mean & Standard Deviation</th>
      <th colspan="2">Center & Reduce</th>
      <th colspan="2">Correlation Matrix</th>
      <th colspan="2">Mirror</th>
    </tr>
    <tr>
      <th>runtime</th>
      <th>% of kernel runtime</th>
      <th>runtime</th>
      <th>% of kernel runtime</th>
      <th>runtime</th>
      <th>% of kernel runtime</th>
      <th>runtime</th>
      <th>% of kernel runtime</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>512 x 512</td>
      <td>0.438 ms</td>
      <td>8.0 %</td>
      <td>0.152 ms</td>
      <td>2.8 %</td>
      <td>4.568 ms</td>
      <td>83.0 %</td>
      <td>0.344 ms</td>
      <td>6.3 %</td>
    </tr>
    <tr>
      <td>2048 x 2048</td>
      <td>7.511 ms</td>
      <td>0.4 %</td>
      <td>19.756 ms</td>
      <td>1.1 %</td>
      <td>1728.818 ms</td>
      <td>97.6 %</td>
      <td>15.451 ms</td>
      <td>0.9 %</td>
    </tr>
  </tbody>
</table>

### 9- panelling

The `np.dot` helper works on `bs x bs` tiles (i.e. 2D tile): each tile of `corr` is a partial sum over a block of `k`, accumulated with += over `n / bs` passes, and block pairing is needed to balance the triangle across threads.

![np.dot helper animation](../images/np_dot_helper.gif)

Panelling changes the unit of work. A panel is a horizontal strip of the corr matrix (i.e. 1D tile): `bs` rows by all of the columns from the diagonal onwards. We keep the entire row range in memory, so the final correlation values of the strip can be computed immediately with a single `np.dot`. The helper has no looping of its own:

```python
@njit(inline='always', fastmath=True)
def _block_helper_panel(dataT, corr, b, bs):
    m = dataT.shape[0]
    i0 = b * bs
    i1 = min(i0 + bs, m)
    corr[i0:i1, i0:] = np.dot(dataT[i0:i1], dataT[i0:].T)
```

The data is transposed once up front in the driver with `dataT = np.ascontiguousarray(data.T)`, so each row of `dataT` is a variable and the dot products walk contiguous memory.

![Panel helper animation](../images/panel_helper.gif)

Panels write to separate rows of `corr`, so they can run in parallel without worrying about race conditions.
Since there is no race condition to avoid, the tile pairing from earlier is removed, which saves the overhead of setting it up.

```python
 ...
    dataT = np.ascontiguousarray(data.T)   # one pass

    for p in prange(nb):
        _block_helper_panel(dataT, corr, p, bs)

    # Tiled mirror
    for b in prange(nb):
        i0 = b * bs
        i1 = min(i0 + bs, m)
        for i in range(i0, i1):
            corr[i, i] = 1.0
            for j in range(i + 1, m):
                corr[j, i] = corr[i, j]
  ...
```

Looking at the stage runtime distribution, most of the savings from panelling were savings attributed to the correlation matrix.

<table>
  <thead>
    <tr>
      <th rowspan="2">Kernel</th>
      <th colspan="2">Mean & Standard Deviation</th>
      <th colspan="2">Center & Reduce</th>
      <th colspan="2">Correlation Matrix</th>
      <th colspan="2">Mirror</th>
    </tr>
    <tr>
      <th>runtime</th>
      <th>% of kernel runtime</th>
      <th>runtime</th>
      <th>% of kernel runtime</th>
      <th>runtime</th>
      <th>% of kernel runtime</th>
      <th>runtime</th>
      <th>% of kernel runtime</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Vectorization</td>
      <td>0.438 ms</td>
      <td>8.0 %</td>
      <td>0.152 ms</td>
      <td>2.8 %</td>
      <td>4.568 ms</td>
      <td>83.0 %</td>
      <td>0.344 ms</td>
      <td>6.3 %</td>
    </tr>
    <tr>
      <td>Panel helper</td>
      <td>0.467 ms</td>
      <td>10.1 %</td>
      <td>3.3 ms</td>
      <td>1.1 %</td>
      <td>3.671 ms</td>
      <td>79.6 %</td>
      <td>0.324 ms</td>
      <td>7.0 %</td>
    </tr>
  </tbody>
</table>

### 10- microkernels

Behind the scenes, `np.dot` doesn't handle matrix multiplication manually but rather hands the tile to a general-purpose BLAS `np.dot` routine. Therefore our next optimization is this microkernel experiment that tries to beat the BLAS `np.dot` implementation with a small 4x4 register-tiled kernel that we write ourselves. Instead of updating `corr[i, j]` in memory on every iteration of `k`, a small tile of `corr` is held in scalar accumulators for the whole `k` loop:

```python
@njit(inline='always', fastmath=True)
def _block_helper_microkernel_2D_10(data, corr, b, bs):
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
                    # add the 16 accumulators into corr[ii:ii+4, jj:jj+4]
                    corr[ii, jj] += c00
                    ...
                    corr[ii + 3, jj + 3] += c33
```

Holding 16 independent accumulators hides floating-point latency, removes the per-iteration store to `corr` (which is also an aliasing barrier that limits vectorization), and gives the compiler fixed trip counts to unroll. Each loaded value of `a` and `b` is reused 4 times.

Three variants were tried:

- 4 x 4 microkernel over the upper triangle, then mirroring to the lower triangle
- 2 x 2 microkernel over the upper triangle, then mirroring to the lower triangle
- 4 x 4 microkernel over the whole matrix, with no mirror stage

| dimensions  | 1D/2D? | mirror stage? | GFLOPS |
| ----------- | ------ | ------------- | ------ |
| n/a (np.dot)| n/a    | Yes           | 18.38  |
| 4x4         | 2D     | Yes           | 11.15  |
| 4x4         | 2D     | No            | 5.69   |
| 2x2         | 1D     | Yes           | 7.05   |

However, it was found that this was ultimately not a faster implementation as the roofline model shows us that the problem is compute bound, not memory bound, and a microkernel is ultimately optimized to enable memory-bound models a better capacity to reuse data.

### 11- 1D, 2D, and no mirror tiles

The next implementation shifts the focus from the `corr matrix` stage briefly to optimize the `mirror` stage. We experimented with mirror stage tiling in three ways: an untiled version that loops over the whole `M x M` matrix, a version that mirrors one panel row at a time (i.e. a 1D tile), and a version that mirrors tile by tile (i.e. a 2D tile, as first introduced in step 5).

![Mirror variants: no tile, 1D tile, 2D tile](../images/mirror_tile_experiments.png)

It was found that the 1D tile performed best, however by a very thin margin, as it sits in the "Goldilocks zone" of data reuse versus overhead due to tile preparation compared to the 2D tile and no tile versions.

### 12- panel helper

This next optimization brings the focus back to the `corr matrix`: here we experiment with removing the tile/panel pairing established in step 5 with the expectation that we might see a modest speedup from removing the code responsible for the overhead of setting it up.

```python
@njit(parallel=True, fastmath=True)
def correlation_panel_no_pairs_12(data, corr, mean, stddev):
    ...
    for p in prange(nb):
        _block_helper_panel(dataT, corr, p, bs)
    ...
```
We don't actually see any speed-up from removing the tile/panel pairing, so we reject this change. This is likely as the pairing logic ensures for a more even distribution of labour across the threads, and by removing it we may end up in positions where some threads are given larger panels to process while other threads get shorter panels; finish their work quickly; then sit idle. Thus, we decide to keep the tile/panel pairing logic.

### 13- trimmed helper (replaced vars with global constants where possible)

This next optimization effort is modest: two small clean-ups to the panel version were implemented.

- `n, m = data.shape` is replaced with the global constants `N` and `M`. Numba freezes globals at compile time, so every loop bound is a known constant, which gives the compiler more room to unroll and vectorize.
- The helper is cut down by a single line: global constant `M` is used in place of fetching the dimension `m` from the matrix size.

```python
@njit(inline='always', fastmath=True)
def _block_helper_trim(dataT, corr, b, bs):
    i0 = b * bs
    i1 = min(i0 + bs, M)
    corr[i0:i1, i0:] = np.dot(dataT[i0:i1], dataT[i0:].T)
```

As expected, modest efforts are rewarded only with modest gains. 

### 14- mirror in the helper

With panelling, the helper produces final correlation values immediately, without needing the partial sums from before. That means we can mirror as we go while the corr panel is still in memory, instead of writing a separate `mirror` stage. This next step moves the mirroring efforts back into the `corr matrix` stage, which saves the extra loop over half of the triangle (N*M/2 fetch operations). The assignment operations are moved from the `mirror` stage into the `corr matrix` stage:

![Mirroring in the helper animation](../images/mirror_in_helper.gif)

The code implementation is as follows:

```python
@njit(inline='always', fastmath=True)
def _block_helper_panel_mirror(dataT, corr, b, bs):
    i0 = b * bs
    i1 = min(i0 + bs, M)
    tmp = np.dot(dataT[i0:i1], dataT[i0:].T)     # (i1-i0) x (m-i0)
    corr[i0:i1, i0:] = tmp                       # diagonal tile + upper triangle
    corr[i1:, i0:i1] = tmp[:, i1 - i0:].T        # mirror into the lower triangle
    for i in range(i0, i1):
        corr[i, i] = 1.0
```

We observed a maximum speed of 23.924 GFLOP/s, which is a speed up so this optimization was adopted. 

### 15- panel sizes

The final optimization was the panel sizes: the panel height `bs` was swept across: 8, 16, 32, 64, 128, 256, and 512. Generally, larger panels make use of memory resources to enable better data reuse. Since the kernel is not memory bound as per the roofline model, it would be good to leverage the resources available to us to their maximum potential.

```python
@njit(parallel=True, fastmath=True)
def correlation_panel_64_15(data, corr, mean, stddev):
    ...
    bs = 64
    ...
    for p in prange(nb):
        _block_helper_panel_mirror(dataT, corr, p, bs)
```

A panel size of 64 was selected as the final configuration, but 128 also performed competitively well against the N=M=512 data size.

![GFLOP/s for panel sizes 16 to 512](../images/panel_sizes.png)

## Final runtime distribution and roofline

At the final configuration (panels of 64 for N = M = 512), 9% of the runtime goes to computing the mean and standard deviation and almost 7% to centering and reducing the data; the remainder is the correlation matrix. As N and M increase, the correlation matrix stage dominates the runtime even more, so any further optimization needs to keep targeting it to scale.

<table>
  <thead>
    <tr>
      <th rowspan="2">Matrix size</th>
      <th colspan="2">Mean & Standard Deviation</th>
      <th colspan="2">Center & Reduce</th>
      <th colspan="2">Correlation Matrix</th>
    </tr>
    <tr>
      <th>runtime</th>
      <th>% of kernel runtime</th>
      <th>runtime</th>
      <th>% of kernel runtime</th>
      <th>runtime</th>
      <th>% of kernel runtime</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>512x512</td>
      <td>0.467 ms</td>
      <td>9.3 %</td>
      <td>0.345 ms</td>
      <td>6.9 %</td>
      <td>4.201 ms</td>
      <td>83.8 %</td>
    </tr>
    <tr>
      <td>2048x2048</td>
      <td>6.811 ms</td>
      <td>2.3 %</td>
      <td>4.727 ms</td>
      <td>1.6 %</td>
      <td>283.630 ms</td>
      <td>96.1 %</td>
    </tr>
  </tbody>
</table>

#### Roofline model:

![Figure 3](../images/correlation_roofline.png)

The Intel MKL implementation sits at 39% of the roof.
The best implementation sits at 35% of the roof, and at 90% of MKL.

The final steps result in only a small delta from the previously optimized `vectorization` kernel. The roofline also shows the problem is compute bound, which means that next steps must focus on optimizing the computation in the correlation matrix stage, to ensure the kernel's performance is scalable.

#### Overall progression

The overall progression for a single run is shown in ![Figure 1](../images/correlation_progression.png).

Please note that kernel performance was not always consistent across runs: due to the quickness of the kernels, even minute things like timing latency, CPU energy settings, or browsers and other background processes taking up cache or computational resources can result in variations in kernel timings across runs. This is why it is crucial to take the average across multiple runs when determining the efficiency of a kernel, as seen in the optimization efforts above. 

## Appendix: PowerPoint printout

The slides of the presentation *Optimizing Correlation*, in order.

![Slide 1](../images/slide_01.png)

![Slide 2](../images/slide_02.png)

![Slide 3](../images/slide_03.png)

![Slide 4](../images/slide_04.png)

![Slide 5](../images/slide_05.png)

![Slide 6](../images/slide_06.png)

![Slide 7](../images/slide_07.png)

![Slide 8](../images/slide_08.png)

![Slide 9](../images/slide_09.png)

![Slide 10](../images/slide_10.png)

![Slide 11](../images/slide_11.png)

![Slide 12](../images/slide_12.png)

![Slide 13](../images/slide_13.png)

![Slide 14](../images/slide_14.png)

![Slide 15](../images/slide_15.png)

![Slide 16](../images/slide_16.png)

![Slide 17](../images/slide_17.png)

![Slide 18](../images/slide_18.png)

![Slide 19](../images/slide_19.png)

![Slide 20](../images/slide_20.png)

![Slide 21](../images/slide_21.png)

![Slide 22](../images/slide_22.png)

![Slide 23](../images/slide_23.png)

![Slide 24](../images/slide_24.png)

![Slide 25](../images/slide_25.png)

![Slide 26](../images/slide_26.png)

![Slide 27](../images/slide_27.png)

![Slide 28](../images/slide_28.png)

![Slide 29](../images/slide_29.png)

![Slide 30](../images/slide_30.png)

![Slide 31](../images/slide_31.png)

![Slide 32](../images/slide_32.png)

![Slide 33](../images/slide_33.png)

![Slide 34](../images/slide_34.png)

![Slide 35](../images/slide_35.png)

![Slide 36](../images/slide_36.png)

![Slide 37](../images/slide_37.png)

![Slide 38](../images/slide_38.png)

![Slide 39](../images/slide_39.png)

![Slide 40](../images/slide_40.png)

![Slide 41](../images/slide_41.png)

![Slide 42](../images/slide_42.png)
