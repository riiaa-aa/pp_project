
package kmeans;

import java.util.concurrent.ForkJoinPool;

public class ParallelKMeansSelfCheck {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {

        testParallelMatchesSequential();
        testDifferentThresholds();
        testEmptyCluster();
        testLargeDataset();
        testResultDefensiveCopying();
        testSharedValidation();
        testSeededInitialization();
        testKEqualsOne();
        testKEqualsPointCount();
        testThreeDimensionalDataset();
        testZeroTolerance();
        testMaxIterationsOneAndClosingAssignment();
        testEmptyInputAndNullElements();
        testPoolLifecycleAndSharedPool();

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

    private static void testResultDefensiveCopying() {

        Point[] data = points(new double[][] {
            {0, 0}, {0, 2},
            {10, 0}, {10, 2}
        });

        Centroid[] initial = {
            new Centroid(new double[] {0, 0}),
            new Centroid(new double[] {10, 0})
        };

        KMeansConfig config = new KMeansConfig(2, 20, 1e-9, 42L, 1);
        KMeansResult result = new ParallelKMeans(config).fit(data, initial);

        initial[0] = new Centroid(new double[] {500, 500});

        int[] assignmentsCopy = result.getAssignments();
        assignmentsCopy[0] = 1;
        assignmentsCopy[1] = 1;

        Centroid[] centroidsCopy = result.getCentroids();
        centroidsCopy[0] = null;

        check(
            sameAssignments(result.getAssignments(), new int[] {0, 0, 1, 1}),
            "Parallel result assignments are protected from external mutation"
        );

        check(
            result.getCentroids()[0] != null
            && Math.abs(result.getCentroids()[0].getCoordinate(0) - 0.0) < 1e-9
            && Math.abs(result.getCentroids()[0].getCoordinate(1) - 1.0) < 1e-9,
            "Parallel result centroids are protected from external mutation"
        );
    }

    private static void testSharedValidation() {

        KMeansConfig config = new KMeansConfig(2, 10, 1e-9, 42L, 2);
        ParallelKMeans model = new ParallelKMeans(config);

        boolean rejectedNull = false;
        try {
            model.fit(null);
        } catch (NullPointerException ex) {
            rejectedNull = true;
        }
        check(rejectedNull, "ParallelKMeans rejects null dataset");

        boolean rejectedSmallDataset = false;
        try {
            model.fit(points(new double[][] {{0, 0}}));
        } catch (IllegalArgumentException ex) {
            rejectedSmallDataset = true;
        }
        check(rejectedSmallDataset, "ParallelKMeans rejects K > dataset size");

        boolean rejectedDimensionMismatch = false;
        try {
            model.fit(points(new double[][] {{0, 0}, {1, 2, 3}}));
        } catch (IllegalArgumentException ex) {
            rejectedDimensionMismatch = true;
        }
        check(rejectedDimensionMismatch, "ParallelKMeans rejects mismatched dimensions");
    }

    private static void testSeededInitialization() {

        Point[] data = points(new double[][] {
            {0, 0}, {0, 1}, {1, 0}, {1, 1},
            {10, 10}, {10, 11}, {11, 10}, {11, 11},
            {20, 0}, {20, 1}, {21, 0}, {21, 1}
        });

        KMeansConfig config = new KMeansConfig(3, 50, 1e-9, 123L, 2);
        SequentialKMeans sequential = new SequentialKMeans(config);
        ParallelKMeans parallel = new ParallelKMeans(config);

        Centroid[] seqInitial = sequential.initialCentroids(data);
        Centroid[] parInitial = parallel.initialCentroids(data);
        check(sameCentroids(seqInitial, parInitial),
            "Seeded initialCentroids match between Sequential and Parallel");

        KMeansResult seqResult = sequential.fit(data);
        KMeansResult parResult = parallel.fit(data);
        check(
            sameCentroids(seqResult.getCentroids(), parResult.getCentroids())
            && sameAssignments(seqResult.getAssignments(), parResult.getAssignments())
            && Math.abs(seqResult.getSse() - parResult.getSse()) < 1e-8
            && seqResult.getIterations() == parResult.getIterations()
            && seqResult.isConverged() == parResult.isConverged(),
            "Seeded fit(Point[]) produces identical results for Sequential and Parallel"
        );
    }

    private static void testKEqualsOne() {

        Point[] data = points(new double[][] {
            {0, 0}, {3, 0}, {0, 3}
        });

        KMeansConfig config = new KMeansConfig(1, 20, 1e-9, 7L, 1);
        KMeansResult seq = new SequentialKMeans(config).fit(data);
        KMeansResult par = new ParallelKMeans(config).fit(data);

        check(
            par.isConverged()
            && Math.abs(par.getCentroids()[0].getCoordinate(0) - 1.0) < 1e-9
            && Math.abs(par.getCentroids()[0].getCoordinate(1) - 1.0) < 1e-9
            && sameAssignments(par.getAssignments(), new int[] {0, 0, 0})
            && Math.abs(par.getSse() - 12.0) < 1e-9
            && sameCentroids(seq.getCentroids(), par.getCentroids()),
            "K = 1 computes exact mean (1,1), SSE 12, and matches Sequential"
        );
    }

    private static void testKEqualsPointCount() {

        Point[] data = points(new double[][] {
            {0, 0}, {5, 0}, {0, 5}, {5, 5}
        });

        KMeansConfig config = new KMeansConfig(data.length, 20, 1e-9, 11L, 1);
        KMeansResult seq = new SequentialKMeans(config).fit(data);
        KMeansResult par = new ParallelKMeans(config).fit(data);

        check(
            par.isConverged()
            && Math.abs(par.getSse()) < 1e-12
            && sameCentroids(seq.getCentroids(), par.getCentroids())
            && sameAssignments(seq.getAssignments(), par.getAssignments()),
            "K = data.length yields SSE 0 and matches Sequential"
        );
    }

    private static void testThreeDimensionalDataset() {

        Point[] data = points(new double[][] {
            {1, 2, 3}, {3, 4, 5}, {5, 6, 7},
            {-10, 0, 2}, {-12, 4, 6},
            {20, -10, 0}, {22, -6, 3}, {24, -2, 6}, {26, 2, 11}
        });
        Centroid[] initial = {
            new Centroid(new double[] {1, 2, 3}),
            new Centroid(new double[] {-10, 0, 2}),
            new Centroid(new double[] {20, -10, 0})
        };

        KMeansConfig config = new KMeansConfig(3, 20, 1e-9, 1L, 2);
        KMeansResult seq = new SequentialKMeans(config).fit(data, initial);
        KMeansResult par = new ParallelKMeans(config).fit(data, initial);

        check(
            par.isConverged()
            && par.getCentroids()[0].getDimensions() == 3
            && sameCentroids(seq.getCentroids(), par.getCentroids())
            && sameAssignments(seq.getAssignments(), par.getAssignments())
            && Math.abs(par.getSse() - 208.0) < 1e-9,
            "3D dataset matches Sequential centroids, assignments, and SSE 208.0"
        );
    }

    private static void testZeroTolerance() {

        Point[] data = points(new double[][] {
            {0, 0}, {0, 2}, {10, 0}, {10, 2}
        });
        Centroid[] initial = {
            new Centroid(new double[] {0, 1}),
            new Centroid(new double[] {10, 1})
        };

        KMeansConfig config = new KMeansConfig(2, 10, 0.0, 1L, 1);
        KMeansResult seq = new SequentialKMeans(config).fit(data, initial);
        KMeansResult par = new ParallelKMeans(config).fit(data, initial);

        check(
            par.isConverged()
            && par.getIterations() == 2
            && seq.getIterations() == par.getIterations()
            && sameAssignments(seq.getAssignments(), par.getAssignments())
            && sameCentroids(seq.getCentroids(), par.getCentroids()),
            "tolerance = 0.0 converges on assignment stabilization at cycle 2 matching Sequential"
        );
    }

    private static void testMaxIterationsOneAndClosingAssignment() {

        Point[] data = points(new double[][] {
            {0}, {1}, {10}
        });
        Centroid[] initial = {
            new Centroid(new double[] {0}),
            new Centroid(new double[] {1})
        };

        KMeansConfig config = new KMeansConfig(2, 1, 1e-12, 1L, 1);
        KMeansResult seq = new SequentialKMeans(config).fit(data, initial);
        KMeansResult par = new ParallelKMeans(config).fit(data, initial);

        check(
            !par.isConverged()
            && par.getIterations() == 1
            && sameCentroids(seq.getCentroids(), par.getCentroids())
            && sameAssignments(par.getAssignments(), new int[] {0, 0, 1})
            && sameAssignments(seq.getAssignments(), par.getAssignments())
            && Math.abs(par.getSse() - 21.25) < 1e-9,
            "maxIterations = 1 runs final assignment cleanly and matches Sequential"
        );
    }

    private static void testEmptyInputAndNullElements() {

        ParallelKMeans model = new ParallelKMeans(new KMeansConfig(1, 10, 1e-6, 1L, 1));

        boolean rejectedEmpty = false;
        try {
            model.fit(new Point[0]);
        } catch (IllegalArgumentException ex) {
            rejectedEmpty = true;
        }
        check(rejectedEmpty, "ParallelKMeans rejects empty Point[] dataset");

        boolean rejectedSingleNull = false;
        try {
            model.fit(new Point[] {null});
        } catch (NullPointerException ex) {
            rejectedSingleNull = true;
        }
        check(rejectedSingleNull, "ParallelKMeans rejects single null element in dataset");

        boolean rejectedLaterNull = false;
        try {
            model.fit(new Point[] {new Point(new double[] {0, 0}), null});
        } catch (NullPointerException ex) {
            rejectedLaterNull = true;
        }
        check(rejectedLaterNull, "ParallelKMeans rejects later null element in dataset");
    }

    private static void testPoolLifecycleAndSharedPool() {

        Point[] data = points(new double[][] {
            {0, 0}, {0, 2}, {10, 0}, {10, 2}
        });
        KMeansConfig config = new KMeansConfig(2, 10, 1e-9, 1L, 1);

        ParallelKMeans owned = new ParallelKMeans(config);
        KMeansResult beforeClose = owned.fit(data);
        owned.close();
        owned.close();

        boolean rejectedAfterClose = false;
        try {
            owned.fit(data);
        } catch (IllegalStateException ex) {
            rejectedAfterClose = true;
        }
        check(
            beforeClose.isConverged() && rejectedAfterClose,
            "Closing owned ParallelKMeans is idempotent and rejects subsequent fit calls"
        );

        ForkJoinPool sharedPool = new ForkJoinPool(2);
        try {
            ParallelKMeans first = new ParallelKMeans(config, sharedPool);
            KMeansResult firstResult = first.fit(data);
            first.close();

            ParallelKMeans second = new ParallelKMeans(config, sharedPool);
            KMeansResult secondResult = second.fit(data);

            check(
                !sharedPool.isShutdown()
                && sameAssignments(firstResult.getAssignments(), secondResult.getAssignments())
                && sameCentroids(firstResult.getCentroids(), secondResult.getCentroids()),
                "Closing a runner with a caller-managed pool leaves shared ForkJoinPool active"
            );
        } finally {
            sharedPool.shutdown();
        }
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
