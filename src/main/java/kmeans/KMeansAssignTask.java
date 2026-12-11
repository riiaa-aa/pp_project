
package kmeans;

import java.util.concurrent.RecursiveAction;
import java.util.concurrent.RecursiveTask;


final class KMeansAssignTask extends RecursiveTask<KMeansAssignTask.PartialResult> {

    private final Point[] data;
    private final Centroid[] centroids;
    private final int[] assignments;

    private final int start;
    private final int end;
    private final int threshold;

    KMeansAssignTask(
            Point[] data,
            Centroid[] centroids,
            int[] assignments,
            int start,
            int end,
            int threshold) {

        this.data = data;
        this.centroids = centroids;
        this.assignments = assignments;
        this.start = start;
        this.end = end;
        this.threshold = threshold;
    }

    @Override
    protected PartialResult compute() {

        int length = end - start;

        if (length <= threshold) {
            return computeDirectly();
        }

        int middle = start + length / 2;

        KMeansAssignTask leftTask = new KMeansAssignTask(
                data, centroids, assignments,
                start, middle, threshold);

        KMeansAssignTask rightTask = new KMeansAssignTask(
                data, centroids, assignments,
                middle, end, threshold);

        leftTask.fork();
        PartialResult rightResult = rightTask.compute();
        PartialResult leftResult = leftTask.join();

        leftResult.combine(rightResult);

        return leftResult;
    }

    private PartialResult computeDirectly() {

        int k = centroids.length;
        int dimensions = centroids[0].getDimensions();

        double[][] sums = new double[k][dimensions];
        int[] counts = new int[k];

        boolean assignmentChanged = false;

        for (int i = start; i < end; i++) {

            int clusterIndex = data[i].nearestCentroid(centroids);

            if (assignments[i] != clusterIndex) {
                assignmentChanged = true;
                assignments[i] = clusterIndex;
            }

            counts[clusterIndex]++;

            for (int d = 0; d < dimensions; d++) {
                sums[clusterIndex][d] += data[i].getCoordinate(d);
            }
        }

        return new PartialResult(sums, counts, assignmentChanged);
    }

  
    static final class PartialResult {

        final double[][] sums;
        final int[] counts;
        boolean assignmentChanged;

        PartialResult(
                double[][] sums,
                int[] counts,
                boolean assignmentChanged) {

            this.sums = sums;
            this.counts = counts;
            this.assignmentChanged = assignmentChanged;
        }

       
    void combine(PartialResult other) {

    for (int c = 0; c < counts.length; c++) {

        counts[c] += other.counts[c];

        for (int d = 0; d < sums[c].length; d++) {
            sums[c][d] += other.sums[c][d];
        }
    }

    assignmentChanged =
            assignmentChanged || other.assignmentChanged;
}
}

    /**
     * Fork/Join task for the closing assignment pass when only cluster labels
     * need to be refreshed and coordinate sums/counts are not needed.
     */
    static final class FinalAssignTask extends RecursiveAction {

        private final Point[] data;
        private final Centroid[] centroids;
        private final int[] assignments;
        private final int start;
        private final int end;
        private final int threshold;

        FinalAssignTask(
                Point[] data,
                Centroid[] centroids,
                int[] assignments,
                int start,
                int end,
                int threshold) {
            this.data = data;
            this.centroids = centroids;
            this.assignments = assignments;
            this.start = start;
            this.end = end;
            this.threshold = threshold;
        }

        @Override
        protected void compute() {
            int length = end - start;
            if (length <= threshold) {
                for (int i = start; i < end; i++) {
                    assignments[i] = data[i].nearestCentroid(centroids);
                }
                return;
            }
            int middle = start + length / 2;
            invokeAll(
                    new FinalAssignTask(
                            data, centroids, assignments, start, middle, threshold),
                    new FinalAssignTask(
                            data, centroids, assignments, middle, end, threshold));
        }
    }
}
