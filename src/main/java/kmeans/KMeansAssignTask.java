
package kmeans;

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
        int curStart = start;
        KMeansAssignTask[] pendingLeft = null;
        int depth = 0;

        while (end - curStart > threshold) {
            int middle = curStart + (end - curStart) / 2;
            KMeansAssignTask leftTask = new KMeansAssignTask(
                    data, centroids, assignments,
                    curStart, middle, threshold);
            leftTask.fork();
            if (pendingLeft == null) {
                pendingLeft = new KMeansAssignTask[32];
            }
            pendingLeft[depth++] = leftTask;
            curStart = middle;
        }

        PartialResult result = computeDirectly(curStart, end);
        for (int i = depth - 1; i >= 0; i--) {
            PartialResult leftResult = pendingLeft[i].join();
            leftResult.combine(result);
            result = leftResult;
        }
        return result;
    }

    private PartialResult computeDirectly(int rangeStart, int rangeEnd) {

        int k = centroids.length;
        int dimensions = centroids[0].getDimensions();

        double[] sums = new double[k * dimensions];
        int[] counts = new int[k];

        boolean assignmentChanged = false;

        for (int i = rangeStart; i < rangeEnd; i++) {

            Point point = data[i];
            int clusterIndex = point.nearestCentroid(centroids);

            if (assignments[i] != clusterIndex) {
                assignmentChanged = true;
                assignments[i] = clusterIndex;
            }

            counts[clusterIndex]++;

            int base = clusterIndex * dimensions;
            for (int d = 0; d < dimensions; d++) {
                sums[base + d] += point.getCoordinate(d);
            }
        }

        return new PartialResult(sums, counts, assignmentChanged);
    }

    static final class PartialResult {

        final double[] sums;
        final int[] counts;
        boolean assignmentChanged;

        PartialResult(
                double[] sums,
                int[] counts,
                boolean assignmentChanged) {

            this.sums = sums;
            this.counts = counts;
            this.assignmentChanged = assignmentChanged;
        }

        void combine(PartialResult other) {
            for (int c = 0; c < counts.length; c++) {
                counts[c] += other.counts[c];
            }
            for (int i = 0; i < sums.length; i++) {
                sums[i] += other.sums[i];
            }
            assignmentChanged =
                    assignmentChanged || other.assignmentChanged;
        }
    }

    /**
     * Fork/Join task for the closing assignment pass that assigns each point to
     * its nearest final centroid and reduces the total SSE in parallel.
     */
    static final class FinalAssignSseTask extends RecursiveTask<Double> {

        private final Point[] data;
        private final Centroid[] centroids;
        private final int[] assignments;
        private final int start;
        private final int end;
        private final int threshold;

        FinalAssignSseTask(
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
        protected Double compute() {
            int curStart = start;
            FinalAssignSseTask[] pendingLeft = null;
            int depth = 0;

            while (end - curStart > threshold) {
                int middle = curStart + (end - curStart) / 2;
                FinalAssignSseTask leftTask = new FinalAssignSseTask(
                        data, centroids, assignments, curStart, middle, threshold);
                leftTask.fork();
                if (pendingLeft == null) {
                    pendingLeft = new FinalAssignSseTask[32];
                }
                pendingLeft[depth++] = leftTask;
                curStart = middle;
            }

            double totalSse = computeDirectly(curStart, end);
            for (int i = depth - 1; i >= 0; i--) {
                totalSse = pendingLeft[i].join() + totalSse;
            }
            return totalSse;
        }

        private double computeDirectly(int rangeStart, int rangeEnd) {
            double localSse = 0.0;
            for (int i = rangeStart; i < rangeEnd; i++) {
                Point point = data[i];
                int bestIndex = 0;
                double bestDistance = point.squaredDistanceTo(centroids[0].asPoint());
                for (int c = 1; c < centroids.length; c++) {
                    double distance = point.squaredDistanceTo(centroids[c].asPoint());
                    if (distance < bestDistance) {
                        bestDistance = distance;
                        bestIndex = c;
                    }
                }
                if (assignments[i] != bestIndex) {
                    assignments[i] = bestIndex;
                }
                localSse += bestDistance;
            }
            return localSse;
        }
    }
}
