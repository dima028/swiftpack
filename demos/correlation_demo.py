import numpy as np
from swiftpack import swiftpack

from swiftpack.scheduler import AutoTileAndParallelizeScheduler, Scheduler



if __name__ == "__main__":
    N = M = 256
    data = np.random.randn(N, M).astype(np.float64)
    expected = np.corrcoef(data, rowvar=False)

    # The kernel centers and scales its input in place, so give it a copy
    input_data = data.copy()
    input_data_transposed = np.zeros((M, N), dtype=np.float64)
    corr = np.zeros((M, M), dtype=np.float64)
    mean = np.zeros(M, dtype=np.float64)
    stddev = np.zeros(M, dtype=np.float64)


    # Function decorated with custom scheduling strategy
    @swiftpack(scheduler=AutoTileAndParallelizeScheduler(), parallel=True, fastmath=True)
    def correlation_swiftpack(data, dataT, corr, mean, stddev):
        n, m = data.shape
        float_n = float(n)
        eps = 0.1

        # Column means and standard deviations
        for j_stats in range(m):
            for i_stats in range(n):
                mean[j_stats] += data[i_stats, j_stats]
            mean[j_stats] /= float_n
            for i_stats in range(n):
                d = data[i_stats, j_stats] - mean[j_stats]
                stddev[j_stats] += d * d
            stddev[j_stats] = (stddev[j_stats] / float_n) ** 0.5
            if stddev[j_stats] <= eps:
                stddev[j_stats] = 1.0

        # Center and reduce the data, and write the transposed copy in the same pass
        for i_center_reduce in range(n):
            for j_center_reduce in range(m):
                data[i_center_reduce, j_center_reduce] = (data[i_center_reduce, j_center_reduce] - mean[j_center_reduce]) / (float_n**0.5 * stddev[j_center_reduce])
                dataT[j_center_reduce, i_center_reduce] = data[i_center_reduce, j_center_reduce]

        # Correlation matrix as a plain matmul nest (dataT @ data), identical in shape to the matmul demo
        for i in range(m):
            for j in range(m):
                for k in range(n):
                    corr[i, j] += dataT[i, k] * data[k, j]

        # The diagonal is exactly 1 by definition
        for i_mirror in range(m):
            corr[i_mirror, i_mirror] = 1.0


    # Run transformed JIT function
    correlation_swiftpack(input_data, input_data_transposed, corr, mean, stddev)

    # Correctness check against NumPy's correlation
    assert np.allclose(corr, expected), "Verification Failed!"
    print("\nResult verified successfully against NumPy!")