package kmeans;

/**
 * The outcome produced by every {@link KMeans} implementation.
 *
 * <p>Member 3 can keep this as the shared result type. Member 4 compares
 * sequential and parallel runs by reading the same fields. Member 2 should
 * return this type rather than a parallel-only result class.
 *
 * <p>The constructor defensively copies the centroid array and the assignment
 * array, and getters return defensive copies so callers cannot mutate the
 * stored result. {@link Centroid} instances themselves are immutable.
 */
public final class KMeansResult {

    private final Centroid[] centroids;
    private final int[] assignments;
    private final int iterations;
    private final boolean converged;
    private final double sse;
    private final int emptyClusterUpdates;

    public KMeansResult(
            Centroid[] centroids,
            int[] assignments,
            int iterations,
            boolean converged,
            double sse,
            int emptyClusterUpdates) {
        if (centroids == null) {
            throw new NullPointerException("centroids must not be null");
        }
        if (centroids.length == 0) {
            throw new IllegalArgumentException("centroids must not be empty");
        }
        if (assignments == null) {
            throw new NullPointerException("assignments must not be null");
        }
        if (assignments.length == 0) {
            throw new IllegalArgumentException("assignments must not be empty");
        }
        if (iterations < 0) {
            throw new IllegalArgumentException("iterations must be >= 0, got " + iterations);
        }
        if (Double.isNaN(sse) || Double.isInfinite(sse) || sse < 0.0) {
            throw new IllegalArgumentException("sse must be finite and >= 0, got " + sse);
        }
        if (emptyClusterUpdates < 0) {
            throw new IllegalArgumentException(
                    "emptyClusterUpdates must be >= 0, got " + emptyClusterUpdates);
        }
        this.centroids = new Centroid[centroids.length];
        int dimensions = -1;
        for (int c = 0; c < centroids.length; c++) {
            if (centroids[c] == null) {
                throw new NullPointerException("centroid " + c + " must not be null");
            }
            if (dimensions == -1) {
                dimensions = centroids[c].getDimensions();
            } else if (centroids[c].getDimensions() != dimensions) {
                throw new IllegalArgumentException(
                        "centroid " + c + " has dimension " + centroids[c].getDimensions()
                                + " but expected " + dimensions);
            }
            this.centroids[c] = centroids[c];
        }
        this.assignments = assignments.clone();
        for (int i = 0; i < this.assignments.length; i++) {
            if (this.assignments[i] < 0 || this.assignments[i] >= this.centroids.length) {
                throw new IllegalArgumentException(
                        "assignment " + i + " out of range 0.." + (this.centroids.length - 1)
                                + ": " + this.assignments[i]);
            }
        }
        this.iterations = iterations;
        this.converged = converged;
        this.sse = sse;
        this.emptyClusterUpdates = emptyClusterUpdates;
    }

    /** Final centroids, in cluster-index order. */
    public Centroid[] getCentroids() {
        return centroids.clone();
    }

    /**
     * Cluster index of each input row. Every value is in {@code 0 .. k-1}.
     * Returns a defensive copy so modifications do not affect this result.
     */
    public int[] getAssignments() {
        return assignments.clone();
    }

    /** Assignment/update cycles actually performed, from 1 through the maximum. */
    public int getIterations() {
        return iterations;
    }

    /**
     * {@code true} when movement fell below tolerance or assignments stabilized.
     * {@code false} when the iteration limit stopped the run.
     */
    public boolean isConverged() {
        return converged;
    }

    /**
     * Within-cluster sum of squared Euclidean distances to the returned
     * centroids. Empty clusters add nothing. Member 4 owns the broader checks.
     */
    public double getSse() {
        return sse;
    }

    /**
     * How many times the empty-cluster rule kept a previous centroid.
     * The same cluster counts again on each later iteration where it is still empty.
     */
    public int getEmptyClusterUpdates() {
        return emptyClusterUpdates;
    }
}
