
package kmeans;

public class ParallelKMeansSelfCheck {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {

        testParallelMatchesSequential();
        testDifferentThresholds();
        testEmptyCluster();
        testLargeDataset();

        System.out.println("\n==============================");
        System.out.println("PASSED: " + passed);
        System.out.println("FAILED: " + failed);
        System.out.println("==============================");

        if (failed > 0) {
            System.out.println("PARALLEL KMEANS CHECKS FAILED");
            System.exit(1);
        }

        System.out.println("ALL PARALLEL CHECKS PASSED");
    }

    private static void testParallelMatchesSequential() {

        Point[] data = points(new double[][] {
            {0, 0}, {0, 1}, {1, 0}, {1, 1},
            {2, 1}, {1, 2},
            {10, 10}, {10, 11}, {11, 10}, {11, 11},
            {12, 10}, {10, 12}
        });

        Centroid[] initial = {
            new Centroid(new double[] {0, 0}),
            new Centroid(new double[] {10, 10})
        };

        KMeansConfig config =
            new KMeansConfig(2, 50, 1e-9, 42L, 2);

        KMeansResult sequential =
            new SequentialKMeans(config).fit(data, initial);

        KMeansResult parallel =
            new ParallelKMeans(config).fit(data, initial);

        check(
            sameAssignments(
                sequential.getAssignments(),
                parallel.getAssignments()
            ),
            "Parallel assignments match Sequential assignments"
        );

        check(
            sameCentroids(
                sequential.getCentroids(),
                parallel.getCentroids()
            ),
            "Parallel centroids match Sequential centroids"
        );

        check(
            Math.abs(sequential.getSse() - parallel.getSse()) < 1e-8,
            "Parallel SSE matches Sequential SSE"
        );

        check(
            parallel.getAssignments().length == data.length,
            "Every point has an assignment"
        );
    }

    private static void testDifferentThresholds() {

        Point[] data = points(new double[][] {
            {0, 0}, {0, 1}, {1, 0}, {1, 1},
            {10, 10}, {10, 11}, {11, 10}, {11, 11}
        });

        Centroid[] initial = {
            new Centroid(new double[] {0, 0}),
            new Centroid(new double[] {10, 10})
        };

        KMeansConfig smallThreshold =
            new KMeansConfig(2, 50, 1e-9, 42L, 1);

        KMeansConfig largeThreshold =
            new KMeansConfig(2, 50, 1e-9, 42L, 1000);

        KMeansResult result1 =
            new ParallelKMeans(smallThreshold).fit(data, initial);

        KMeansResult result2 =
            new ParallelKMeans(largeThreshold).fit(data, initial);

        check(
            sameAssignments(
                result1.getAssignments(),
                result2.getAssignments()
            ),
            "Different thresholds produce the same assignments"
        );

        check(
            sameCentroids(
                result1.getCentroids(),
                result2.getCentroids()
            ),
            "Different thresholds produce the same centroids"
        );
    }

    private static void testEmptyCluster() {

        Point[] data = points(new double[][] {
            {0, 0}, {0, 2},
            {10, 0}, {10, 2}
        });

        Centroid[] initial = {
            new Centroid(new double[] {0, 1}),
            new Centroid(new double[] {5, 5}),
            new Centroid(new double[] {10, 1})
        };

        KMeansConfig config =
            new KMeansConfig(3, 10, 1e-9, 42L, 1);

        KMeansResult result =
            new ParallelKMeans(config).fit(data, initial);

        check(
            result.getEmptyClusterUpdates() > 0,
            "Empty cluster is detected"
        );

        check(
            Math.abs(result.getCentroids()[1].getCoordinate(0) - 5.0) < 1e-9
            && Math.abs(result.getCentroids()[1].getCoordinate(1) - 5.0) < 1e-9,
            "Empty cluster keeps its previous centroid"
        );
    }

    private static void testLargeDataset() {

        double[][] values = new double[10000][2];

        for (int i = 0; i < values.length; i++) {

            if (i < 5000) {
                values[i][0] = i % 100;
                values[i][1] = i % 50;
            } else {
                values[i][0] = 1000 + (i % 100);
                values[i][1] = 1000 + (i % 50);
            }
        }

        Point[] data = points(values);

        Centroid[] initial = {
            new Centroid(new double[] {0, 0}),
            new Centroid(new double[] {1000, 1000})
        };

        KMeansConfig config =
            new KMeansConfig(2, 50, 1e-9, 42L, 100);

        KMeansResult result =
            new ParallelKMeans(config).fit(data, initial);

        check(
            result.getAssignments().length == 10000,
            "Large dataset: all 10000 points are assigned"
        );

        check(
            !Double.isNaN(result.getSse())
            && !Double.isInfinite(result.getSse()),
            "Large dataset: SSE is finite"
        );
    }

    private static Point[] points(double[][] values) {

        Point[] result = new Point[values.length];

        for (int i = 0; i < values.length; i++) {
            result[i] = new Point(values[i]);
        }

        return result;
    }

    private static boolean sameAssignments(int[] a, int[] b) {

        if (a.length != b.length) {
            return false;
        }

        for (int i = 0; i < a.length; i++) {
            if (a[i] != b[i]) {
                return false;
            }
        }

        return true;
    }

    private static boolean sameCentroids(Centroid[] a, Centroid[] b) {

        if (a.length != b.length) {
            return false;
        }

        for (int c = 0; c < a.length; c++) {

            if (a[c].getDimensions() != b[c].getDimensions()) {
                return false;
            }

            for (int d = 0; d < a[c].getDimensions(); d++) {

                if (Math.abs(
                    a[c].getCoordinate(d) - b[c].getCoordinate(d)
                ) > 1e-8) {
                    return false;
                }
            }
        }

        return true;
    }

    private static void check(boolean condition, String message) {

        if (condition) {
            passed++;
            System.out.println("PASS: " + message);
        } else {
            failed++;
            System.out.println("FAIL: " + message);
        }
    }
}
