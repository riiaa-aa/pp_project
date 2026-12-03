
package kmeans;

import java.util.Random;
import java.util.concurrent.ForkJoinPool;


public final class ParallelKMeans implements KMeans {

    private final KMeansConfig config;
    private final ForkJoinPool pool;

    public ParallelKMeans(KMeansConfig config) {

        if (config == null) {
            throw new NullPointerException("config must not be null");
        }

        this.config = config;
        this.pool = new ForkJoinPool();
    }

    public KMeansConfig getConfig() {
        return config;
    }

    
    public KMeansResult fit(Point[] data) {
        return fit(data, null);
    }

    
    public KMeansResult fit(Point[] data, Centroid[] suppliedCentroids) {

        int dimensions = validateData(data);
        int k = config.getK();

        if (k > data.length) {
            throw new IllegalArgumentException(
                    "K (" + k + ") cannot exceed the number of points ("
                            + data.length + ")");
        }

        Centroid[] centroids = suppliedCentroids == null
                ? selectInitialCentroids(data)
                : copyCentroids(suppliedCentroids, dimensions);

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

            KMeansAssignTask.PartialResult result =
                    parallelAssign(data, centroids, assignments);

            UpdateStats stats = updateCentroids(
                    centroids, result.sums, result.counts);

            emptyClusterUpdates += stats.emptyClusters;

            if (!result.assignmentChanged
                    || stats.maxMovement < tolerance) {

                converged = true;
                break;
            }
        }

    
        parallelAssign(data, centroids, assignments);

        double sse = calculateSSE(data, centroids, assignments);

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


    private static UpdateStats updateCentroids(
            Centroid[] centroids,
            double[][] sums,
            int[] counts) {

        int dimensions = centroids[0].getDimensions();

        double maxMovement = 0.0;
        int emptyClusters = 0;
        int totalAssigned = 0;

        for (int c = 0; c < centroids.length; c++) {

            totalAssigned += counts[c];

            if (counts[c] == 0) {
                emptyClusters++;
                continue;
            }

            double[] mean = new double[dimensions];

            for (int d = 0; d < dimensions; d++) {
                mean[d] = sums[c][d] / counts[c];
            }

            Centroid updated = new Centroid(mean);

            double movement =
                    centroids[c].euclideanDistanceTo(updated);

            if (movement > maxMovement) {
                maxMovement = movement;
            }

            centroids[c] = updated;
        }

        if (totalAssigned == 0) {
            throw new IllegalStateException(
                    "No points were assigned to any cluster");
        }

        return new UpdateStats(maxMovement, emptyClusters);
    }

 
    public Centroid[] initialCentroids(Point[] data) {

        validateData(data);

        if (config.getK() > data.length) {
            throw new IllegalArgumentException(
                    "K (" + config.getK()
                            + ") cannot exceed the number of points ("
                            + data.length + ")");
        }

        return selectInitialCentroids(data);
    }

    private Centroid[] selectInitialCentroids(Point[] data) {

        int n = data.length;
        int k = config.getK();

        int[] indices = new int[n];

        for (int i = 0; i < n; i++) {
            indices[i] = i;
        }

        Random random = new Random(config.getSeed());

        for (int i = 0; i < k; i++) {

            int swapWith = i + random.nextInt(n - i);

            int temp = indices[i];
            indices[i] = indices[swapWith];
            indices[swapWith] = temp;
        }

        Centroid[] centroids = new Centroid[k];

        for (int c = 0; c < k; c++) {
            centroids[c] = Centroid.fromPoint(data[indices[c]]);
        }

        return centroids;
    }

  
    private static double calculateSSE(
            Point[] data,
            Centroid[] centroids,
            int[] assignments) {

        double sse = 0.0;

        for (int i = 0; i < data.length; i++) {
            sse += data[i].squaredDistanceTo(
                    centroids[assignments[i]].asPoint());
        }

        return sse;
    }

 
    private static int validateData(Point[] data) {

        if (data == null) {
            throw new NullPointerException("dataset must not be null");
        }

        if (data.length == 0) {
            throw new IllegalArgumentException(
                    "dataset must contain at least one point");
        }

        if (data[0] == null) {
            throw new NullPointerException("point 0 must not be null");
        }

        int dimensions = data[0].getDimensions();

        for (int i = 0; i < data.length; i++) {

            Point point = data[i];

            if (point == null) {
                throw new NullPointerException(
                        "point " + i + " must not be null");
            }

            if (point.getDimensions() != dimensions) {
                throw new IllegalArgumentException(
                        "point " + i + " has dimension "
                                + point.getDimensions()
                                + " but expected " + dimensions);
            }
        }

        return dimensions;
    }


    private Centroid[] copyCentroids(
            Centroid[] supplied,
            int dimensions) {

        if (supplied == null) {
            throw new NullPointerException(
                    "supplied centroids must not be null");
        }

        if (supplied.length != config.getK()) {
            throw new IllegalArgumentException(
                    "expected " + config.getK()
                            + " centroids, got " + supplied.length);
        }

        Centroid[] copy = new Centroid[supplied.length];

        for (int c = 0; c < supplied.length; c++) {

            if (supplied[c] == null) {
                throw new NullPointerException(
                        "centroid " + c + " must not be null");
            }

            if (supplied[c].getDimensions() != dimensions) {
                throw new IllegalArgumentException(
                        "centroid " + c + " has dimension "
                                + supplied[c].getDimensions()
                                + " but expected " + dimensions);
            }

            copy[c] = new Centroid(
                    supplied[c].copyCoordinates());
        }

        return copy;
    }


    private static final class UpdateStats {

        final double maxMovement;
        final int emptyClusters;

        UpdateStats(double maxMovement, int emptyClusters) {
            this.maxMovement = maxMovement;
            this.emptyClusters = emptyClusters;
        }
    }
}
