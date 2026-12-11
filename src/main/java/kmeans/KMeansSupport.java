package kmeans;

import java.util.Random;

/**
 * Package-private helpers shared by {@link SequentialKMeans} and
 * {@link ParallelKMeans} so validation, centroid sampling, centroid copying,
 * centroid recalculation from sums, and SSE calculation stay consistent without
 * coupling sequential and parallel assignment.
 */
final class KMeansSupport {

    private KMeansSupport() {
    }

    /** Validates that {@code data} is non-empty and all points share one dimension. */
    static int validateData(Point[] data) {
        if (data == null) {
            throw new NullPointerException("dataset must not be null");
        }
        if (data.length == 0) {
            throw new IllegalArgumentException("dataset must contain at least one point");
        }
        if (data[0] == null) {
            throw new NullPointerException("point 0 must not be null");
        }
        int dimensions = data[0].getDimensions();
        for (int i = 0; i < data.length; i++) {
            Point point = data[i];
            if (point == null) {
                throw new NullPointerException("point " + i + " must not be null");
            }
            if (point.getDimensions() != dimensions) {
                throw new IllegalArgumentException(
                        "point " + i + " has dimension " + point.getDimensions()
                                + " but expected " + dimensions);
            }
        }
        return dimensions;
    }

    /** Ensures {@code k} does not exceed the number of dataset points. */
    static void validateK(int k, int pointCount) {
        if (k > pointCount) {
            throw new IllegalArgumentException(
                    "K (" + k + ") cannot exceed the number of points (" + pointCount + ")");
        }
    }

    /**
     * Samples {@code k} distinct dataset rows deterministically according to
     * {@code config.getInitMethod()} and {@code config.getSeed()}.
     */
    static Centroid[] selectInitialCentroids(Point[] data, KMeansConfig config) {
        if (config.getInitMethod() == KMeansConfig.InitMethod.KMEANS_PLUS_PLUS) {
            return selectKMeansPlusPlusCentroids(data, config);
        }
        return selectRandomCentroids(data, config);
    }

    private static Centroid[] selectRandomCentroids(Point[] data, KMeansConfig config) {
        int n = data.length;
        int k = config.getK();
        int[] indices = new int[n];
        for (int i = 0; i < n; i++) {
            indices[i] = i;
        }
        Random random = new Random(config.getSeed());
        for (int i = 0; i < k; i++) {
            int swapWith = i + random.nextInt(n - i);
            int tmp = indices[i];
            indices[i] = indices[swapWith];
            indices[swapWith] = tmp;
        }
        Centroid[] centroids = new Centroid[k];
        for (int c = 0; c < k; c++) {
            centroids[c] = Centroid.fromPoint(data[indices[c]]);
        }
        return centroids;
    }

    private static Centroid[] selectKMeansPlusPlusCentroids(Point[] data, KMeansConfig config) {
        int n = data.length;
        int k = config.getK();
        Random random = new Random(config.getSeed());
        Centroid[] centroids = new Centroid[k];

        int firstIndex = random.nextInt(n);
        centroids[0] = Centroid.fromPoint(data[firstIndex]);
        if (k == 1) {
            return centroids;
        }

        boolean[] chosen = new boolean[n];
        chosen[firstIndex] = true;
        double[] minDistSq = new double[n];
        Point firstPoint = centroids[0].asPoint();
        for (int i = 0; i < n; i++) {
            if (!chosen[i]) {
                minDistSq[i] = data[i].squaredDistanceTo(firstPoint);
            }
        }

        for (int c = 1; c < k; c++) {
            double totalWeight = 0.0;
            for (int i = 0; i < n; i++) {
                if (!chosen[i]) {
                    totalWeight += minDistSq[i];
                }
            }

            int selected;
            if (totalWeight <= 0.0 || Double.isNaN(totalWeight) || Double.isInfinite(totalWeight)) {
                selected = pickUniformUnchosen(chosen, n - c, random);
            } else {
                double target = random.nextDouble() * totalWeight;
                double cumulative = 0.0;
                selected = -1;
                int lastPositive = -1;
                for (int i = 0; i < n; i++) {
                    if (!chosen[i] && minDistSq[i] > 0.0) {
                        lastPositive = i;
                        cumulative += minDistSq[i];
                        if (cumulative >= target) {
                            selected = i;
                            break;
                        }
                    }
                }
                if (selected == -1) {
                    selected = lastPositive != -1
                            ? lastPositive
                            : pickUniformUnchosen(chosen, n - c, random);
                }
            }

            chosen[selected] = true;
            minDistSq[selected] = 0.0;
            centroids[c] = Centroid.fromPoint(data[selected]);

            if (c + 1 < k) {
                Point added = centroids[c].asPoint();
                for (int i = 0; i < n; i++) {
                    if (!chosen[i] && minDistSq[i] > 0.0) {
                        double distSq = data[i].squaredDistanceTo(added);
                        if (distSq < minDistSq[i]) {
                            minDistSq[i] = distSq;
                        }
                    }
                }
            }
        }

        return centroids;
    }

    private static int pickUniformUnchosen(boolean[] chosen, int remainingCount, Random random) {
        int pickOffset = random.nextInt(remainingCount);
        for (int i = 0; i < chosen.length; i++) {
            if (!chosen[i]) {
                if (pickOffset == 0) {
                    return i;
                }
                pickOffset--;
            }
        }
        throw new IllegalStateException("no unchosen points available");
    }

    /** Validates and defensively copies a caller-supplied centroid array. */
    static Centroid[] copyCentroids(Centroid[] supplied, int k, int dimensions) {
        if (supplied == null) {
            throw new NullPointerException("supplied centroids must not be null");
        }
        if (supplied.length != k) {
            throw new IllegalArgumentException(
                    "expected " + k + " centroids, got " + supplied.length);
        }
        Centroid[] copy = new Centroid[supplied.length];
        for (int c = 0; c < supplied.length; c++) {
            if (supplied[c] == null) {
                throw new NullPointerException("centroid " + c + " must not be null");
            }
            if (supplied[c].getDimensions() != dimensions) {
                throw new IllegalArgumentException(
                        "centroid " + c + " has dimension " + supplied[c].getDimensions()
                                + " but expected " + dimensions);
            }
            copy[c] = supplied[c];
        }
        return copy;
    }

    /** Updates {@code centroids} in place from accumulated per-cluster sums and counts. */
    static UpdateStats updateCentroids(
            Centroid[] centroids,
            double[][] sums,
            int[] counts,
            int expectedPointCount) {
        return applyClusterUpdates(centroids, sums, null, counts, expectedPointCount);
    }

    /**
     * Updates {@code centroids} in place from a flat {@code k * dimensions}
     * sums buffer without allocating intermediate per-cluster arrays.
     */
    static UpdateStats updateCentroids(
            Centroid[] centroids,
            double[] flatSums,
            int[] counts,
            int expectedPointCount) {
        return applyClusterUpdates(centroids, null, flatSums, counts, expectedPointCount);
    }

    private static UpdateStats applyClusterUpdates(
            Centroid[] centroids,
            double[][] matrixSums,
            double[] flatSums,
            int[] counts,
            int expectedPointCount) {
        int dimensions = centroids[0].getDimensions();
        int emptyClusters = 0;
        double maxMovement = 0.0;
        int assigned = 0;
        for (int c = 0; c < centroids.length; c++) {
            int count = counts[c];
            assigned += count;
            Cluster cluster = new Cluster(c, centroids[c]);
            Cluster.Recalculation recalculation = matrixSums != null
                    ? cluster.recalculateFromSums(matrixSums[c], count)
                    : cluster.recalculateFromSumsSlice(flatSums, c * dimensions, count);
            centroids[c] = recalculation.getCentroid();
            if (recalculation.isEmpty()) {
                emptyClusters++;
            }
            if (recalculation.getMovement() > maxMovement) {
                maxMovement = recalculation.getMovement();
            }
        }
        if (assigned != expectedPointCount) {
            throw new IllegalStateException(
                    "assignment counts add up to " + assigned
                            + ", expected " + expectedPointCount);
        }
        return new UpdateStats(maxMovement, emptyClusters);
    }

    /** Computes within-cluster sum of squared Euclidean distances. */
    static double sumOfSquaredErrors(Point[] data, Centroid[] centroids, int[] assignments) {
        double sse = 0.0;
        for (int i = 0; i < data.length; i++) {
            sse += data[i].squaredDistanceTo(centroids[assignments[i]].asPoint());
        }
        return sse;
    }

    /** Summary of one centroid update cycle across all clusters. */
    static final class UpdateStats {
        final double maxMovement;
        final int emptyClusters;

        UpdateStats(double maxMovement, int emptyClusters) {
            this.maxMovement = maxMovement;
            this.emptyClusters = emptyClusters;
        }
    }
}
