package kmeans;

/**
 * The outcome produced by every {@link KMeans} implementation.
 *
 * <p>Member 3 can keep this as the shared result type. Member 4 compares
 * sequential and parallel runs by reading the same fields. Member 2 should
 * return this type rather than a parallel-only result class.
 *
 * <p>The constructor copies the centroid objects and the assignment array.
 * Centroids are immutable. Callers must not modify the array returned by
 * {@link #getAssignments()}.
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
        if (assignments == null) {
            throw new NullPointerException("assignments must not be null");
        }
        this.centroids = new Centroid[centroids.length];
        for (int c = 0; c < centroids.length; c++) {
            if (centroids[c] == null) {
                throw new NullPointerException("centroid " + c + " must not be null");
            }
            this.centroids[c] = new Centroid(centroids[c].copyCoordinates());
        }
        this.assignments = assignments.clone();
        this.iterations = iterations;
        this.converged = converged;
        this.sse = sse;
        this.emptyClusterUpdates = emptyClusterUpdates;
    }

    /** Final centroids, in cluster-index order. */
    public Centroid[] getCentroids() {
        return centroids.clone();
    }

    /** Cluster index of each input row. Every value is in {@code 0 .. k-1}. */
    public int[] getAssignments() {
        return assignments;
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
