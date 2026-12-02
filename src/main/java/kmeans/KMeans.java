package kmeans;

/**
 * The contract shared by sequential and parallel K-Means.
 *
 * <p>Member 2's class should be declared {@code implements KMeans}. It should
 * accept a {@link KMeansConfig}, read {@link KMeansConfig#getParallelThreshold()}
 * when splitting Fork/Join tasks, use {@link Point} and {@link Centroid}, and
 * return a {@link KMeansResult}. This interface has no Fork/Join method, so
 * the sequential class does not depend on the parallel framework.
 *
 * <p>Both runs must use {@link Point#nearestCentroid(Centroid[])} if their
 * labels are to match on ties: the smaller cluster index wins.
 */
public interface KMeans {

    KMeansConfig getConfig();

    /**
     * Cluster {@code data}. Row {@code i} receives {@code assignments[i]}.
     * Initial centroids are copied from distinct rows.
     */
    KMeansResult fit(Point[] data);

    /**
     * Cluster {@code data} from the given centroids. Pass {@code null} to
     * sample centroids with the configured seed. A non-null array is copied.
     */
    KMeansResult fit(Point[] data, Centroid[] initialCentroids);

    /**
     * The centroids {@link #fit(Point[])} would start from. Member 2 should
     * pass this array into the parallel run when the two runs must match.
     */
    Centroid[] initialCentroids(Point[] data);
}
