package kmeans;

/**
 * The numbers that both K-Means implementations must share.
 *
 * <p>One object is easier to pass and to check than the same four numbers
 * copied into every method. Invalid values are rejected here, so a sequential
 * run and a later parallel run cannot be configured differently by accident.
 *
 * <p>{@code parallelThreshold} is the smallest number of points Member 2
 * should give to one Fork/Join task. {@link SequentialKMeans} does not read
 * it. The sequential constructor stores the default so a parallel class can
 * read a complete configuration without a second settings type.
 */
public final class KMeansConfig {

    /** Centroid initialization strategy. */
    public enum InitMethod {
        RANDOM,
        KMEANS_PLUS_PLUS
    }

    /** Used when the caller does not choose a Fork/Join split size. */
    public static final int DEFAULT_PARALLEL_THRESHOLD = 1000;

    private final int k;
    private final int maxIterations;
    private final double tolerance;
    private final long seed;
    private final int parallelThreshold;
    private final InitMethod initMethod;

    public KMeansConfig(int k, int maxIterations, double tolerance, long seed) {
        this(k, maxIterations, tolerance, seed, DEFAULT_PARALLEL_THRESHOLD, InitMethod.RANDOM);
    }

    /**
     * @param k                  number of clusters, must be {@code >= 1}
     * @param maxIterations      maximum assignment/update cycles, must be {@code >= 1}
     * @param tolerance          stop when max centroid movement is strictly below this
     *                           value; must be finite and {@code >= 0}
     * @param seed               seed for centroid sampling
     * @param parallelThreshold  minimum points per parallel task, must be {@code >= 1}
     */
    public KMeansConfig(
            int k, int maxIterations, double tolerance, long seed, int parallelThreshold) {
        this(k, maxIterations, tolerance, seed, parallelThreshold, InitMethod.RANDOM);
    }

    /**
     * @param k                  number of clusters, must be {@code >= 1}
     * @param maxIterations      maximum assignment/update cycles, must be {@code >= 1}
     * @param tolerance          stop when max centroid movement is strictly below this
     *                           value; must be finite and {@code >= 0}
     * @param seed               seed for centroid sampling
     * @param parallelThreshold  minimum points per parallel task, must be {@code >= 1}
     * @param initMethod         centroid initialization strategy, must not be {@code null}
     */
    public KMeansConfig(
            int k,
            int maxIterations,
            double tolerance,
            long seed,
            int parallelThreshold,
            InitMethod initMethod) {
        if (k <= 0) {
            throw new IllegalArgumentException("K must be >= 1, got " + k);
        }
        if (maxIterations <= 0) {
            throw new IllegalArgumentException(
                    "maxIterations must be >= 1, got " + maxIterations);
        }
        if (Double.isNaN(tolerance) || Double.isInfinite(tolerance) || tolerance < 0.0) {
            throw new IllegalArgumentException(
                    "tolerance must be finite and >= 0, got " + tolerance);
        }
        if (parallelThreshold <= 0) {
            throw new IllegalArgumentException(
                    "parallelThreshold must be >= 1, got " + parallelThreshold);
        }
        if (initMethod == null) {
            throw new NullPointerException("initMethod must not be null");
        }
        this.k = k;
        this.maxIterations = maxIterations;
        this.tolerance = tolerance;
        this.seed = seed;
        this.parallelThreshold = parallelThreshold;
        this.initMethod = initMethod;
    }

    public int getK() {
        return k;
    }

    public int getMaxIterations() {
        return maxIterations;
    }

    public double getTolerance() {
        return tolerance;
    }

    public long getSeed() {
        return seed;
    }

    public int getParallelThreshold() {
        return parallelThreshold;
    }

    public InitMethod getInitMethod() {
        return initMethod;
    }
}
