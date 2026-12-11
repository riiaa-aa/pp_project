package kmeans;

/**
 * Sequential Lloyd K-Means (Member 1), using the shared Member 3 types.
 *
 * <p>This class implements {@link KMeans}. It does not implement Fork/Join.
 * {@link KMeansConfig#getParallelThreshold()} is stored for Member 2 and is
 * not read here.
 *
 * <p><b>Distance.</b> Assignment and SSE use squared Euclidean distance from
 * {@link Point}. Centroid movement uses {@link Centroid#euclideanDistanceTo}
 * so the tolerance is in the same units as the coordinates.
 *
 * <p><b>Tie-break.</b> {@link Point#nearestCentroid} keeps the smaller index.
 *
 * <p><b>Empty clusters.</b> When a cluster's assignment count is zero, the update
 * keeps the previous centroid and does not divide by zero.
 *
 * <p><b>Initialization.</b> {@link #initialCentroids} copies {@code k} distinct
 * dataset rows with a partial Fisher-Yates shuffle driven by {@link Random}
 * and {@link KMeansConfig#getSeed()}. The same row order, {@code k}, and seed
 * always produce the same centroids. Duplicate coordinates may still be chosen
 * from different rows. {@code k} larger than the number of rows is rejected.
 * {@code k} larger than the number of distinct coordinates is allowed and can
 * leave a cluster empty.
 *
 * <p><b>Stopping.</b> After each assignment-plus-update cycle the algorithm
 * stops when the maximum Euclidean centroid movement is strictly below the
 * tolerance, when no point changed cluster during that cycle's assignment, or
 * when the cycle count reaches the maximum. The first two outcomes are
 * reported as converged. A tolerance of {@code 0} never succeeds on the
 * movement test. The loop cannot run past the maximum.
 *
 * <p>A stable assignment is consistent: the centroids being assigned to are
 * already the means of that same labeling, so the update does not move them.
 * A tolerance stop or an iteration-limit stop can be different. The closing
 * assignment below then makes every returned label the nearest final centroid.
 * Those centroids remain the means of the labeling that was updated. If the
 * closing assignment changes a label, a centroid is still that previous mean,
 * not the mean of the new label set. A further update is not run, because that
 * would ignore the tolerance or the iteration limit.
 */
public final class SequentialKMeans implements KMeans {

    private final KMeansConfig config;

    public SequentialKMeans(KMeansConfig config) {
        if (config == null) {
            throw new NullPointerException("config must not be null");
        }
        this.config = config;
    }

    public KMeansConfig getConfig() {
        return config;
    }

    public KMeansResult fit(Point[] data) {
        return fit(data, null);
    }

    public KMeansResult fit(Point[] data, Centroid[] suppliedCentroids) {
        int dimensions = KMeansSupport.validateData(data);
        int k = config.getK();
        KMeansSupport.validateK(k, data.length);

        Centroid[] centroids = suppliedCentroids == null
                ? KMeansSupport.selectInitialCentroids(data, config)
                : KMeansSupport.copyCentroids(suppliedCentroids, k, dimensions);

        int[] assignments = new int[data.length];
        for (int i = 0; i < assignments.length; i++) {
            assignments[i] = -1;
        }

        int iterations = 0;
        boolean converged = false;
        int emptyClusterUpdates = 0;
        int maxIterations = config.getMaxIterations();
        double tolerance = config.getTolerance();

        for (int iteration = 1; iteration <= maxIterations; iteration++) {
            iterations = iteration;
            boolean assignmentChanged = assign(data, centroids, assignments);
            KMeansSupport.UpdateStats stats = update(data, centroids, assignments);
            emptyClusterUpdates += stats.emptyClusters;
            if (!assignmentChanged || stats.maxMovement < tolerance) {
                converged = true;
                break;
            }
        }

        // The in-loop assignment used the centroids from before this cycle's
        // update. Re-assign so the returned labels and SSE match the centroids
        // that are actually returned. This pass does not move centroids and
        // does not count as another iteration.
        assign(data, centroids, assignments);

        double sse = KMeansSupport.sumOfSquaredErrors(data, centroids, assignments);
        return new KMeansResult(
                centroids,
                assignments,
                iterations,
                converged,
                sse,
                emptyClusterUpdates);
    }

    public Centroid[] initialCentroids(Point[] data) {
        KMeansSupport.validateData(data);
        KMeansSupport.validateK(config.getK(), data.length);
        return KMeansSupport.selectInitialCentroids(data, config);
    }

    /**
     * @return {@code true} when any label differs from the value already stored
     */
    private static boolean assign(Point[] data, Centroid[] centroids, int[] assignments) {
        boolean changed = false;
        for (int i = 0; i < data.length; i++) {
            int cluster = data[i].nearestCentroid(centroids);
            if (cluster != assignments[i]) {
                changed = true;
                assignments[i] = cluster;
            }
        }
        return changed;
    }

    private static KMeansSupport.UpdateStats update(
            Point[] data, Centroid[] centroids, int[] assignments) {
        int k = centroids.length;
        int dimensions = centroids[0].getDimensions();
        double[][] sums = new double[k][dimensions];
        int[] counts = new int[k];

        for (int i = 0; i < data.length; i++) {
            int cluster = assignments[i];
            if (cluster < 0 || cluster >= k) {
                throw new IllegalStateException(
                        "point " + i + " has invalid cluster assignment " + cluster);
            }
            counts[cluster]++;
            Point point = data[i];
            for (int d = 0; d < dimensions; d++) {
                sums[cluster][d] += point.getCoordinate(d);
            }
        }

        return KMeansSupport.updateCentroids(centroids, sums, counts, data.length);
    }
}
