
package kmeans;

import java.util.concurrent.ForkJoinPool;


public final class ParallelKMeans implements KMeans, AutoCloseable {

    private final KMeansConfig config;
    private final ForkJoinPool pool;
    private final boolean ownsPool;
    private final Object poolLock = new Object();
    private int activeFits = 0;
    private boolean closed = false;

    public ParallelKMeans(KMeansConfig config) {
        this(config, new ForkJoinPool(), true);
    }

    /**
     * Creates a parallel K-Means runner using a caller-managed {@link ForkJoinPool}.
     * Closing this instance will not shut down the supplied pool.
     */
    public ParallelKMeans(KMeansConfig config, ForkJoinPool pool) {
        this(config, pool, false);
    }

    private ParallelKMeans(KMeansConfig config, ForkJoinPool pool, boolean ownsPool) {

        if (config == null) {
            throw new NullPointerException("config must not be null");
        }
        if (pool == null) {
            throw new NullPointerException("pool must not be null");
        }

        this.config = config;
        this.pool = pool;
        this.ownsPool = ownsPool;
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

        synchronized (poolLock) {
            if (closed) {
                throw new IllegalStateException("ParallelKMeans has been closed");
            }
            activeFits++;
        }

        try {
            for (int iteration = 1; iteration <= maxIterations; iteration++) {

                iterations = iteration;

                KMeansAssignTask.PartialResult result =
                        parallelAssign(data, centroids, assignments);

                KMeansSupport.UpdateStats stats = KMeansSupport.updateCentroids(
                        centroids, result.sums, result.counts, data.length);

                emptyClusterUpdates += stats.emptyClusters;

                if (!result.assignmentChanged
                        || stats.maxMovement < tolerance) {

                    converged = true;
                    break;
                }
            }

            parallelAssignFinal(data, centroids, assignments);
        } finally {
            boolean shouldShutdown = false;
            synchronized (poolLock) {
                activeFits--;
                if (closed && activeFits == 0 && ownsPool) {
                    shouldShutdown = true;
                }
            }
            if (shouldShutdown) {
                pool.shutdown();
            }
        }

        double sse = KMeansSupport.sumOfSquaredErrors(data, centroids, assignments);

        return new KMeansResult(
                centroids,
                assignments,
                iterations,
                converged,
                sse,
                emptyClusterUpdates);
    }

   
    private KMeansAssignTask.PartialResult parallelAssign(
            Point[] data,
            Centroid[] centroids,
            int[] assignments) {

        KMeansAssignTask task = new KMeansAssignTask(
                data,
                centroids,
                assignments,
                0,
                data.length,
                config.getParallelThreshold());

        return pool.invoke(task);
    }

    private void parallelAssignFinal(
            Point[] data,
            Centroid[] centroids,
            int[] assignments) {

        KMeansAssignTask.FinalAssignTask task = new KMeansAssignTask.FinalAssignTask(
                data,
                centroids,
                assignments,
                0,
                data.length,
                config.getParallelThreshold());

        pool.invoke(task);
    }

    /**
     * Marks this instance as closed and shuts down its owned {@link ForkJoinPool}
     * once any in-flight {@code fit} calls complete.
     */
    @Override
    public void close() {
        boolean shouldShutdown = false;
        synchronized (poolLock) {
            if (closed) {
                return;
            }
            closed = true;
            if (activeFits == 0 && ownsPool) {
                shouldShutdown = true;
            }
        }
        if (shouldShutdown) {
            pool.shutdown();
        }
    }


    public Centroid[] initialCentroids(Point[] data) {

        KMeansSupport.validateData(data);
        KMeansSupport.validateK(config.getK(), data.length);

        return KMeansSupport.selectInitialCentroids(data, config);
    }
}
