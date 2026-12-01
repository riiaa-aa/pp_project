package kmeans;

import java.util.Arrays;
import java.util.Random;

/**
 * Sequential Lloyd K-Means (Member 1).
 *
 * <p>This class is the reference sequential algorithm. It does not implement
 * Fork/Join, benchmarking, visualization, or a dataset loader. Member 3 owns
 * the shared types ({@code Point}, {@code Cluster}, {@code KMeans},
 * {@code DatasetLoader}, {@code KMeansConfig}, {@code KMeansResult}). Until
 * those exist, observations are plain {@code double[]} rows and the outcome
 * is the nested {@link Result} type.
 *
 * <p><b>Distance.</b> Assignment and SSE use squared Euclidean distance.
 * A square root would not change which centroid is nearest. Centroid movement
 * used for the tolerance test is the ordinary Euclidean distance, so the
 * tolerance is in the same units as the coordinates.
 *
 * <p><b>Tie-break.</b> If two centroids are equally near, the point is
 * assigned to the smaller cluster index. {@link #nearestCentroid} is the
 * single place that rule is applied.
 *
 * <p><b>Empty clusters.</b> If a cluster receives no points, its previous
 * centroid is kept. The update never divides by zero.
 *
 * <p><b>Initialization.</b> {@link #initialCentroids} copies {@code k}
 * distinct dataset rows chosen with a partial Fisher-Yates shuffle driven by
 * {@link Random} and the configured seed. The same row order, {@code k}, and
 * seed always produce the same centroids. {@code java.util.Random} is
 * specified, so the sequence does not depend on which vendor JVM is used.
 * Duplicate coordinates may still be chosen when they occupy different rows.
 * {@code k} larger than the number of rows is rejected. {@code k} larger than
 * the number of distinct coordinate vectors is allowed and can leave a
 * cluster empty; that case uses the empty-cluster rule above.
 *
 * <p><b>Stopping.</b> After each assignment-plus-update cycle the algorithm
 * stops when either
 * <ul>
 *   <li>the maximum Euclidean centroid movement is strictly below
 *       {@code tolerance}, or</li>
 *   <li>no point changed cluster (the centroids were just recomputed from
 *       those assignments, so they match), or</li>
 *   <li>the cycle count reaches {@code maxIterations}.</li>
 * </ul>
 * The first two outcomes are reported as converged. The third is the
 * iteration limit. A tolerance of {@code 0} never succeeds on the movement
 * test ({@code movement < 0} is impossible); stable assignments or the
 * iteration limit still stop the loop. The loop is bounded by
 * {@code maxIterations}, so it cannot run forever.
 *
 * <p><b>Closing assignment.</b> Each cycle assigns points to the centroids
 * from the previous cycle, then moves the centroids to the means. Before the
 * result is returned, points are assigned once more to those final centroids.
 * Every returned label is therefore the nearest final centroid (ties keep the
 * smaller index), and SSE is computed from that pair. The returned centroids
 * remain the means of the partition used by the last update. At convergence
 * the closing assignment does not change any label, so the centroids are also
 * the means of the returned partition. On an early stop the closing assignment
 * can move a label; the centroid is then still the previous mean, not the mean
 * of the new label set. A further update is not run, because that would ignore
 * the iteration limit or the tolerance.
 */
public final class SequentialKMeans {

    private final int k;
    private final int maxIterations;
    private final double tolerance;
    private final long seed;

    /**
     * @param k              number of clusters, must be {@code >= 1}
     * @param maxIterations  maximum assignment/update cycles, must be {@code >= 1}
     * @param tolerance      stop when max centroid movement is strictly below this
     *                       value; must be finite and {@code >= 0}
     * @param seed           seed for {@link Random} used only by
     *                       {@link #initialCentroids}
     */
    public SequentialKMeans(int k, int maxIterations, double tolerance, long seed) {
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
        this.k = k;
        this.maxIterations = maxIterations;
        this.tolerance = tolerance;
        this.seed = seed;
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

    /**
     * Cluster {@code data}. Each row is one point. Initial centroids are
     * copied from distinct rows; see {@link #initialCentroids}.
     *
     * @throws NullPointerException     if {@code data} or a row is null
     * @throws IllegalArgumentException if the dataset, dimensions, or coordinates
     *                                  are invalid, or if {@code k} exceeds the
     *                                  number of rows
     */
    public Result fit(double[][] data) {
        return fit(data, null);
    }

    /**
     * Cluster {@code data} starting from {@code suppliedCentroids}.
     *
     * <p>Pass {@code null} to select centroids with the seeded sampler.
     * A non-null array is copied and used as iteration 0. Member 2 should pass
     * the array returned by {@link #initialCentroids} when the parallel run
     * must start from the same places. Supplied centroids are not required to
     * be rows of {@code data}; they must be finite and have the right shape.
     */
    public Result fit(double[][] data, double[][] suppliedCentroids) {
        int dimensions = validateData(data);
        if (k > data.length) {
            throw new IllegalArgumentException(
                    "K (" + k + ") cannot exceed the number of points (" + data.length + ")");
        }

        double[][] centroids = suppliedCentroids == null
                ? selectInitialCentroids(data, dimensions)
                : copyCentroids(suppliedCentroids, dimensions, true);

        int[] assignments = new int[data.length];
        Arrays.fill(assignments, -1);

        int iterations = 0;
        boolean converged = false;
        int emptyClusterUpdates = 0;

        for (int iteration = 1; iteration <= maxIterations; iteration++) {
            iterations = iteration;
            boolean assignmentChanged = assign(data, centroids, assignments);
            UpdateStats stats = update(data, centroids, assignments, dimensions);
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

        double sse = sumOfSquaredErrors(data, centroids, assignments);
        return new Result(
                centroids,
                assignments,
                iterations,
                converged,
                sse,
                emptyClusterUpdates);
    }

    /**
     * Distinct initial centroids for this dataset, as a new array.
     * Member 2 can cluster in parallel from this same start.
     */
    public double[][] initialCentroids(double[][] data) {
        int dimensions = validateData(data);
        if (k > data.length) {
            throw new IllegalArgumentException(
                    "K (" + k + ") cannot exceed the number of points (" + data.length + ")");
        }
        return selectInitialCentroids(data, dimensions);
    }

    /**
     * Squared Euclidean distance. Both vectors must be non-null and the same length.
     */
    public static double squaredEuclidean(double[] a, double[] b) {
        if (a == null || b == null) {
            throw new NullPointerException("vectors must not be null");
        }
        if (a.length != b.length) {
            throw new IllegalArgumentException(
                    "dimension mismatch: " + a.length + " vs " + b.length);
        }
        double sum = 0.0;
        for (int i = 0; i < a.length; i++) {
            double delta = a[i] - b[i];
            sum += delta * delta;
        }
        return sum;
    }

    /**
     * Index of the nearest centroid. Equal distances keep the smaller index.
     */
    public static int nearestCentroid(double[] point, double[][] centroids) {
        if (point == null) {
            throw new NullPointerException("point must not be null");
        }
        if (centroids == null || centroids.length == 0) {
            throw new IllegalArgumentException("centroids must contain at least one centroid");
        }
        int bestIndex = 0;
        double bestDistance = squaredEuclidean(point, centroids[0]);
        for (int c = 1; c < centroids.length; c++) {
            double distance = squaredEuclidean(point, centroids[c]);
            if (distance < bestDistance) {
                bestDistance = distance;
                bestIndex = c;
            }
        }
        return bestIndex;
    }

    private double[][] selectInitialCentroids(double[][] data, int dimensions) {
        int n = data.length;
        int[] indices = new int[n];
        for (int i = 0; i < n; i++) {
            indices[i] = i;
        }
        Random random = new Random(seed);
        for (int i = 0; i < k; i++) {
            int swapWith = i + random.nextInt(n - i);
            int tmp = indices[i];
            indices[i] = indices[swapWith];
            indices[swapWith] = tmp;
        }
        double[][] centroids = new double[k][dimensions];
        for (int c = 0; c < k; c++) {
            System.arraycopy(data[indices[c]], 0, centroids[c], 0, dimensions);
        }
        return centroids;
    }

    /**
     * Writes a cluster index into {@code assignments} for every point.
     *
     * @return {@code true} when any point's cluster index differs from the
     *         value already stored (use {@code -1} for "not yet assigned")
     */
    private static boolean assign(double[][] data, double[][] centroids, int[] assignments) {
        boolean changed = false;
        for (int i = 0; i < data.length; i++) {
            int cluster = nearestCentroid(data[i], centroids);
            if (cluster != assignments[i]) {
                changed = true;
                assignments[i] = cluster;
            }
        }
        return changed;
    }

    /**
     * Replaces every centroid with the mean of its points. An empty cluster
     * keeps the centroid already stored in {@code centroids}.
     */
    private static UpdateStats update(
            double[][] data, double[][] centroids, int[] assignments, int dimensions) {
        int clusterCount = centroids.length;
        double[][] next = new double[clusterCount][dimensions];
        int[] counts = new int[clusterCount];

        for (int i = 0; i < data.length; i++) {
            int cluster = assignments[i];
            if (cluster < 0 || cluster >= clusterCount) {
                throw new IllegalStateException(
                        "assignment " + cluster + " for point " + i + " is outside 0.."
                                + (clusterCount - 1));
            }
            counts[cluster]++;
            double[] point = data[i];
            double[] sum = next[cluster];
            for (int d = 0; d < dimensions; d++) {
                sum[d] += point[d];
            }
        }

        int assigned = 0;
        for (int c = 0; c < clusterCount; c++) {
            assigned += counts[c];
        }
        if (assigned != data.length) {
            throw new IllegalStateException(
                    "assignment counts add up to " + assigned + ", expected " + data.length);
        }

        int emptyClusters = 0;
        double maxMovement = 0.0;
        for (int c = 0; c < clusterCount; c++) {
            if (counts[c] == 0) {
                emptyClusters++;
                System.arraycopy(centroids[c], 0, next[c], 0, dimensions);
            } else {
                double[] mean = next[c];
                for (int d = 0; d < dimensions; d++) {
                    mean[d] /= counts[c];
                }
            }
            if (!isFinite(next[c])) {
                throw new IllegalArgumentException(
                        "centroid " + c + " is not finite after the update; "
                                + "input coordinates may be too large to sum");
            }
            double movement = Math.sqrt(squaredEuclidean(centroids[c], next[c]));
            if (movement > maxMovement) {
                maxMovement = movement;
            }
            System.arraycopy(next[c], 0, centroids[c], 0, dimensions);
        }
        return new UpdateStats(maxMovement, emptyClusters);
    }

    private static double sumOfSquaredErrors(
            double[][] data, double[][] centroids, int[] assignments) {
        double sse = 0.0;
        for (int i = 0; i < data.length; i++) {
            sse += squaredEuclidean(data[i], centroids[assignments[i]]);
        }
        return sse;
    }

    private static int validateData(double[][] data) {
        if (data == null) {
            throw new NullPointerException("dataset must not be null");
        }
        if (data.length == 0) {
            throw new IllegalArgumentException("dataset must contain at least one point");
        }
        if (data[0] == null) {
            throw new NullPointerException("point 0 must not be null");
        }
        int dimensions = data[0].length;
        if (dimensions == 0) {
            throw new IllegalArgumentException("points must have at least one dimension");
        }
        for (int i = 0; i < data.length; i++) {
            double[] point = data[i];
            if (point == null) {
                throw new NullPointerException("point " + i + " must not be null");
            }
            if (point.length != dimensions) {
                throw new IllegalArgumentException(
                        "point " + i + " has dimension " + point.length
                                + " but expected " + dimensions);
            }
            for (int d = 0; d < dimensions; d++) {
                if (Double.isNaN(point[d]) || Double.isInfinite(point[d])) {
                    throw new IllegalArgumentException(
                            "point " + i + " coordinate " + d
                                    + " must be finite, got " + point[d]);
                }
            }
        }
        return dimensions;
    }

    private double[][] copyCentroids(double[][] supplied, int dimensions, boolean checkK) {
        if (supplied == null) {
            throw new NullPointerException("centroids must not be null");
        }
        if (checkK && supplied.length != k) {
            throw new IllegalArgumentException(
                    "expected " + k + " centroids, got " + supplied.length);
        }
        double[][] copy = new double[supplied.length][dimensions];
        for (int c = 0; c < supplied.length; c++) {
            double[] centroid = supplied[c];
            if (centroid == null) {
                throw new NullPointerException("centroid " + c + " must not be null");
            }
            if (centroid.length != dimensions) {
                throw new IllegalArgumentException(
                        "centroid " + c + " has dimension " + centroid.length
                                + " but expected " + dimensions);
            }
            for (int d = 0; d < dimensions; d++) {
                if (Double.isNaN(centroid[d]) || Double.isInfinite(centroid[d])) {
                    throw new IllegalArgumentException(
                            "centroid " + c + " coordinate " + d
                                    + " must be finite, got " + centroid[d]);
                }
            }
            System.arraycopy(centroid, 0, copy[c], 0, dimensions);
        }
        return copy;
    }

    private static boolean isFinite(double[] values) {
        for (int i = 0; i < values.length; i++) {
            if (Double.isNaN(values[i]) || Double.isInfinite(values[i])) {
                return false;
            }
        }
        return true;
    }

    private static final class UpdateStats {
        final double maxMovement;
        final int emptyClusters;

        UpdateStats(double maxMovement, int emptyClusters) {
            this.maxMovement = maxMovement;
            this.emptyClusters = emptyClusters;
        }
    }

    /**
     * Outcome of one sequential run. Member 3 can replace this nested type
     * with the shared result class; the fields below are the values to copy.
     *
     * <p>The constructor stores copies of the centroid and assignment arrays.
     * Getters return those stored arrays; callers must not modify them.
     */
    public static final class Result {
        private final double[][] centroids;
        private final int[] assignments;
        private final int iterations;
        private final boolean converged;
        private final double sse;
        private final int emptyClusterUpdates;

        Result(
                double[][] centroids,
                int[] assignments,
                int iterations,
                boolean converged,
                double sse,
                int emptyClusterUpdates) {
            this.centroids = new double[centroids.length][];
            for (int c = 0; c < centroids.length; c++) {
                this.centroids[c] = centroids[c].clone();
            }
            this.assignments = assignments.clone();
            this.iterations = iterations;
            this.converged = converged;
            this.sse = sse;
            this.emptyClusterUpdates = emptyClusterUpdates;
        }

        /** Final centroids, one row per cluster, in cluster-index order. */
        public double[][] getCentroids() {
            return centroids;
        }

        /** Cluster index of each input row. Every value is in {@code 0 .. k-1}. */
        public int[] getAssignments() {
            return assignments;
        }

        /** Assignment/update cycles actually performed, from 1 through {@code maxIterations}. */
        public int getIterations() {
            return iterations;
        }

        /**
         * {@code true} when movement fell below tolerance or assignments
         * stabilized. {@code false} when the iteration limit stopped the run.
         */
        public boolean isConverged() {
            return converged;
        }

        /**
         * Within-cluster sum of squared Euclidean distances (inertia).
         * Empty clusters add nothing because they contain no points.
         * Member 4 owns the broader SSE checks; this is the value those
         * checks can compare.
         */
        public double getSse() {
            return sse;
        }

        /**
         * How many times the empty-cluster rule kept a previous centroid.
         * The same cluster counts again on each later iteration where it is
         * still empty.
         */
        public int getEmptyClusterUpdates() {
            return emptyClusterUpdates;
        }
    }
}
