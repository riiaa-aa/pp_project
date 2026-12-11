
package kmeans;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReferenceArray;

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
        testDuplicateAndIdenticalPoints();
        testHighDimensionalEquivalence();
        testLargeCoordinatesAndSumOverflow();
        testConcurrentFitsAndActiveCloseLifecycle();
        testFinalAssignmentAndSseAfterLastUpdate();
        testMultipleThresholdsLargeAndHighDim();
        testEdgeCasesFinalSseAcrossThresholds();
        testTieBreakingAndFlatSumsIndexing();
        testKMeansPlusPlusCompatibility();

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

    private static void testDuplicateAndIdenticalPoints() {
        Point[] duplicates = points(new double[][] {
            {1, 1}, {1, 1}, {5, 5}, {5, 5}, {9, 9}, {9, 9}
        });
        Centroid[] dupInitial = {
            new Centroid(new double[] {1, 1}),
            new Centroid(new double[] {5, 5}),
            new Centroid(new double[] {9, 9})
        };
        KMeansConfig dupConfig = new KMeansConfig(3, 20, 1e-9, 1L, 2);
        KMeansResult seqDup = new SequentialKMeans(dupConfig).fit(duplicates, dupInitial);
        KMeansResult parDup = new ParallelKMeans(dupConfig).fit(duplicates, dupInitial);

        check(
            sameAssignments(seqDup.getAssignments(), parDup.getAssignments())
            && sameCentroids(seqDup.getCentroids(), parDup.getCentroids())
            && seqDup.getIterations() == parDup.getIterations()
            && seqDup.isConverged() == parDup.isConverged()
            && Math.abs(seqDup.getSse() - parDup.getSse()) < 1e-9
            && Math.abs(parDup.getSse()) < 1e-9,
            "Duplicate points: Parallel matches Sequential with SSE 0"
        );

        double[][] identicalRows = new double[10][3];
        for (int i = 0; i < identicalRows.length; i++) {
            identicalRows[i][0] = 4.0;
            identicalRows[i][1] = 4.0;
            identicalRows[i][2] = 4.0;
        }
        Point[] identical = points(identicalRows);
        KMeansConfig identicalConfig = new KMeansConfig(4, 10, 1e-9, 5L, 2);
        KMeansResult seqIdent = new SequentialKMeans(identicalConfig).fit(identical);
        KMeansResult parIdent = new ParallelKMeans(identicalConfig).fit(identical);

        boolean allClusterZero = true;
        for (int label : parIdent.getAssignments()) {
            if (label != 0) {
                allClusterZero = false;
                break;
            }
        }
        check(
            allClusterZero
            && sameAssignments(seqIdent.getAssignments(), parIdent.getAssignments())
            && sameCentroids(seqIdent.getCentroids(), parIdent.getCentroids())
            && seqIdent.getEmptyClusterUpdates() == parIdent.getEmptyClusterUpdates()
            && parIdent.getEmptyClusterUpdates() >= 3
            && Math.abs(parIdent.getSse()) < 1e-9,
            "All-identical points with K > 1: ties go to cluster 0 and empty clusters match Sequential"
        );
    }

    private static void testHighDimensionalEquivalence() {
        int n = 120;
        int dimensions = 6;
        int k = 4;
        double[][] raw = new double[n][dimensions];
        for (int i = 0; i < n; i++) {
            int group = i % k;
            double base = group * 25.0;
            for (int d = 0; d < dimensions; d++) {
                raw[i][d] = base + ((i / k + d) % 5) * 0.5;
            }
        }
        Point[] data = points(raw);
        KMeansConfig config = new KMeansConfig(k, 50, 1e-9, 17L, 15);

        KMeansResult seq = new SequentialKMeans(config).fit(data);
        KMeansResult par = new ParallelKMeans(config).fit(data);

        double sseTol = Math.max(1e-8, 1e-10 * Math.max(seq.getSse(), par.getSse()));
        check(
            par.getCentroids()[0].getDimensions() == dimensions
            && sameAssignments(seq.getAssignments(), par.getAssignments())
            && sameCentroids(seq.getCentroids(), par.getCentroids())
            && seq.getIterations() == par.getIterations()
            && seq.isConverged() == par.isConverged()
            && Math.abs(seq.getSse() - par.getSse()) <= sseTol,
            "6D dataset: Parallel matches Sequential centroids, assignments, iterations, and SSE"
        );
    }

    private static void testLargeCoordinatesAndSumOverflow() {
        Point[] largeFinite = points(new double[][] {
            {1e100, 0.0}, {1e100, 2e100},
            {5e100, 0.0}, {5e100, 2e100}
        });
        Centroid[] initial = {
            new Centroid(new double[] {1e100, 0.0}),
            new Centroid(new double[] {5e100, 0.0})
        };
        KMeansConfig largeConfig = new KMeansConfig(2, 20, 1e-6, 1L, 1);
        KMeansResult seqLarge = new SequentialKMeans(largeConfig).fit(largeFinite, initial);
        KMeansResult parLarge = new ParallelKMeans(largeConfig).fit(largeFinite, initial);

        double sseTol = Math.max(1e-8, 1e-10 * Math.max(seqLarge.getSse(), parLarge.getSse()));
        check(
            sameAssignments(seqLarge.getAssignments(), parLarge.getAssignments())
            && Math.abs(seqLarge.getSse() - parLarge.getSse()) <= sseTol,
            "Large finite coordinates (1e100): Parallel matches Sequential assignments and SSE"
        );

        Point[] overflowData = points(new double[][] {{1e308, 0.0}, {1e308, 0.0}});
        boolean parRejectedOverflow = false;
        try {
            new ParallelKMeans(new KMeansConfig(1, 5, 1e-6, 1L, 1)).fit(overflowData);
        } catch (IllegalArgumentException ex) {
            parRejectedOverflow = true;
        }
        check(parRejectedOverflow,
            "ParallelKMeans rejects coordinate sum overflow to Infinity cleanly");
    }

    private static void testConcurrentFitsAndActiveCloseLifecycle() {
        Point[] data = points(new double[][] {
            {0, 0}, {0, 2}, {2, 0}, {2, 2},
            {20, 20}, {20, 22}, {22, 20}, {22, 22}
        });
        Centroid[] initial = {
            new Centroid(new double[] {0, 0}),
            new Centroid(new double[] {20, 20})
        };
        KMeansConfig config = new KMeansConfig(2, 30, 1e-9, 1L, 2);
        final KMeansResult expected = new SequentialKMeans(config).fit(data, initial);

        final int threads = 4;
        ExecutorService executor = Executors.newFixedThreadPool(threads);
        final ParallelKMeans sharedRunner = new ParallelKMeans(config);
        try {
            final CountDownLatch ready = new CountDownLatch(threads);
            final CountDownLatch startGate = new CountDownLatch(1);
            final CountDownLatch done = new CountDownLatch(threads);
            final AtomicReferenceArray<KMeansResult> results =
                    new AtomicReferenceArray<KMeansResult>(threads);
            final AtomicReferenceArray<Throwable> errors =
                    new AtomicReferenceArray<Throwable>(threads);

            for (int t = 0; t < threads; t++) {
                final int slot = t;
                executor.submit(new Runnable() {
                    public void run() {
                        ready.countDown();
                        try {
                            startGate.await();
                            results.set(slot, sharedRunner.fit(data, initial));
                        } catch (Throwable ex) {
                            errors.set(slot, ex);
                        } finally {
                            done.countDown();
                        }
                    }
                });
            }

            boolean allReady = ready.await(5, TimeUnit.SECONDS);
            startGate.countDown();
            boolean allDone = done.await(10, TimeUnit.SECONDS);

            boolean allMatched = allReady && allDone;
            for (int t = 0; t < threads; t++) {
                if (errors.get(t) != null || results.get(t) == null) {
                    allMatched = false;
                    break;
                }
                KMeansResult r = results.get(t);
                if (!sameAssignments(expected.getAssignments(), r.getAssignments())
                        || !sameCentroids(expected.getCentroids(), r.getCentroids())
                        || Math.abs(expected.getSse() - r.getSse()) > 1e-9) {
                    allMatched = false;
                    break;
                }
            }
            check(allMatched,
                "Concurrent fit() calls on one ParallelKMeans instance produce identical valid results");
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
            check(false, "Concurrent fit() test interrupted");
        } finally {
            sharedRunner.close();
            executor.shutdownNow();
        }

        // Test closing an owned pool while a fit() is actively executing
        double[][] largeRaw = new double[150_000][6];
        for (int i = 0; i < largeRaw.length; i++) {
            int cluster = i % 6;
            for (int d = 0; d < 6; d++) {
                largeRaw[i][d] = cluster * 50.0 + ((i + d) % 11);
            }
        }
        final Point[] largeData = points(largeRaw);
        KMeansConfig activeConfig = new KMeansConfig(6, 25, 1e-9, 13L, 2000);
        final ParallelKMeans ownedActive = new ParallelKMeans(activeConfig);
        final CountDownLatch fitStarted = new CountDownLatch(1);
        final KMeansResult[] activeResult = new KMeansResult[1];
        final Throwable[] activeError = new Throwable[1];

        Thread worker = new Thread(new Runnable() {
            public void run() {
                fitStarted.countDown();
                try {
                    activeResult[0] = ownedActive.fit(largeData);
                } catch (Throwable ex) {
                    activeError[0] = ex;
                }
            }
        });
        worker.start();
        boolean observedInParallelAssign = false;
        try {
            fitStarted.await(5, TimeUnit.SECONDS);
            // Wait until worker is inside parallelAssign (guaranteed after activeFits++)
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(10);
            while (worker.isAlive() && System.nanoTime() < deadline) {
                for (StackTraceElement frame : worker.getStackTrace()) {
                    if ("kmeans.ParallelKMeans".equals(frame.getClassName())
                            && "parallelAssign".equals(frame.getMethodName())) {
                        observedInParallelAssign = true;
                        break;
                    }
                }
                if (observedInParallelAssign) {
                    break;
                }
                Thread.yield();
            }
            ownedActive.close();
            worker.join(20_000);
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
            check(false, "Active-fit close test interrupted");
            ownedActive.close();
            return;
        }

        boolean postCloseRejected = false;
        try {
            ownedActive.fit(data);
        } catch (IllegalStateException ex) {
            postCloseRejected = true;
        }
        check(
            observedInParallelAssign
            && !worker.isAlive()
            && activeError[0] == null
            && activeResult[0] != null
            && activeResult[0].getAssignments().length == largeData.length
            && postCloseRejected,
            "close() during active parallelAssign() lets in-flight fit finish before rejecting subsequent calls"
        );
    }

    private static void testFinalAssignmentAndSseAfterLastUpdate() {
        Point[] tolData = points(new double[][] {{0, 0}, {2, 0}, {10, 0}});
        Centroid[] tolStart = {
            new Centroid(new double[] {0, 0}),
            new Centroid(new double[] {2, 0})
        };
        KMeansConfig tolConfig = new KMeansConfig(2, 10, 4.6, 1L, 1);
        KMeansResult seqTol = new SequentialKMeans(tolConfig).fit(tolData, tolStart);
        KMeansResult parTol = new ParallelKMeans(tolConfig).fit(tolData, tolStart);

        check(
            parTol.isConverged()
            && parTol.getIterations() == 1
            && sameAssignments(parTol.getAssignments(), new int[] {0, 0, 1})
            && sameAssignments(seqTol.getAssignments(), parTol.getAssignments())
            && sameCentroids(seqTol.getCentroids(), parTol.getCentroids())
            && Math.abs(parTol.getSse() - 20.0) < 1e-9
            && Math.abs(seqTol.getSse() - parTol.getSse()) < 1e-9,
            "Tolerance-stopped final assignment updates shifted label and computes exact SSE 20.0"
        );

        Point[] multiData = points(new double[][] {
            {0, 0}, {1, 0}, {2, 0}, {10, 0}, {11, 0}
        });
        Centroid[] multiStart = {
            new Centroid(new double[] {0, 0}),
            new Centroid(new double[] {1, 0})
        };
        KMeansConfig maxIterConfig = new KMeansConfig(2, 1, 1e-12, 1L, 1);
        KMeansResult seqMulti = new SequentialKMeans(maxIterConfig).fit(multiData, multiStart);
        KMeansResult parMulti = new ParallelKMeans(maxIterConfig).fit(multiData, multiStart);

        check(
            !parMulti.isConverged()
            && parMulti.getIterations() == 1
            && sameAssignments(parMulti.getAssignments(), new int[] {0, 0, 0, 1, 1})
            && sameAssignments(seqMulti.getAssignments(), parMulti.getAssignments())
            && sameCentroids(seqMulti.getCentroids(), parMulti.getCentroids())
            && Math.abs(parMulti.getSse() - 46.0) < 1e-9
            && Math.abs(seqMulti.getSse() - parMulti.getSse()) < 1e-9,
            "maxIterations=1 closing pass reassigns multiple shifted points and matches sequential SSE 46.0"
        );
    }

    private static void testMultipleThresholdsLargeAndHighDim() {
        int[] thresholds = {1, 2, 1000};

        double[][] largeValues = new double[12_000][2];
        for (int i = 0; i < largeValues.length; i++) {
            int group = i % 4;
            double cx = (group % 2) * 100.0;
            double cy = (group / 2) * 100.0;
            largeValues[i][0] = cx + (i % 13) - 6.0;
            largeValues[i][1] = cy + ((i / 4) % 11) - 5.0;
        }
        Point[] largeData = points(largeValues);
        KMeansConfig largeBase = new KMeansConfig(4, 30, 1e-9, 21L, 1000);
        KMeansResult seqLarge = new SequentialKMeans(largeBase).fit(largeData);

        boolean largeAllMatch = true;
        for (int threshold : thresholds) {
            KMeansConfig cfg = new KMeansConfig(4, 30, 1e-9, 21L, threshold);
            try (ParallelKMeans parRunner = new ParallelKMeans(cfg)) {
                KMeansResult parLarge = parRunner.fit(largeData);
                double tol = Math.max(1e-8, 1e-10 * Math.max(seqLarge.getSse(), parLarge.getSse()));
                if (!sameAssignments(seqLarge.getAssignments(), parLarge.getAssignments())
                        || !sameCentroids(seqLarge.getCentroids(), parLarge.getCentroids())
                        || Math.abs(seqLarge.getSse() - parLarge.getSse()) > tol) {
                    largeAllMatch = false;
                    break;
                }
            }
        }
        check(
            largeAllMatch,
            "12,000-point dataset matches Sequential assignments, centroids, and SSE for thresholds 1, 2, 1000"
        );

        double[][] highDimValues = new double[600][6];
        for (int i = 0; i < highDimValues.length; i++) {
            int group = i % 4;
            for (int d = 0; d < 6; d++) {
                highDimValues[i][d] = group * 30.0 + ((i + d) % 7) * 0.5;
            }
        }
        Point[] highDimData = points(highDimValues);
        KMeansConfig highBase = new KMeansConfig(4, 40, 1e-9, 17L, 1000);
        KMeansResult seqHigh = new SequentialKMeans(highBase).fit(highDimData);

        boolean highAllMatch = true;
        for (int threshold : thresholds) {
            KMeansConfig cfg = new KMeansConfig(4, 40, 1e-9, 17L, threshold);
            try (ParallelKMeans parRunner = new ParallelKMeans(cfg)) {
                KMeansResult parHigh = parRunner.fit(highDimData);
                double tol = Math.max(1e-8, 1e-10 * Math.max(seqHigh.getSse(), parHigh.getSse()));
                if (!sameAssignments(seqHigh.getAssignments(), parHigh.getAssignments())
                        || !sameCentroids(seqHigh.getCentroids(), parHigh.getCentroids())
                        || Math.abs(seqHigh.getSse() - parHigh.getSse()) > tol) {
                    highAllMatch = false;
                    break;
                }
            }
        }
        check(
            highAllMatch,
            "600-point 6D dataset matches Sequential assignments, centroids, and SSE for thresholds 1, 2, 1000"
        );
    }

    private static void testEdgeCasesFinalSseAcrossThresholds() {
        int[] thresholds = {1, 2, 1000};

        Point[] emptyData = points(new double[][] {
            {0, 0}, {0, 2}, {10, 0}, {10, 2}, {20, 0}, {20, 2}
        });
        Centroid[] emptyStart = {
            new Centroid(new double[] {0, 0}),
            new Centroid(new double[] {5, 5}),
            new Centroid(new double[] {10, 0}),
            new Centroid(new double[] {20, 0})
        };
        KMeansResult seqEmpty = new SequentialKMeans(
                new KMeansConfig(4, 15, 1e-9, 1L, 1000)).fit(emptyData, emptyStart);
        boolean emptyMatch = true;
        for (int threshold : thresholds) {
            try (ParallelKMeans parRunner = new ParallelKMeans(
                    new KMeansConfig(4, 15, 1e-9, 1L, threshold))) {
                KMeansResult parEmpty = parRunner.fit(emptyData, emptyStart);
                if (!sameAssignments(seqEmpty.getAssignments(), parEmpty.getAssignments())
                        || !sameCentroids(seqEmpty.getCentroids(), parEmpty.getCentroids())
                        || seqEmpty.getEmptyClusterUpdates() != parEmpty.getEmptyClusterUpdates()
                        || Math.abs(seqEmpty.getSse() - parEmpty.getSse()) > 1e-9) {
                    emptyMatch = false;
                    break;
                }
            }
        }
        check(
            emptyMatch,
            "Empty-cluster final assignment and SSE match Sequential across thresholds 1, 2, 1000"
        );

        Point[] dupData = points(new double[][] {
            {1, 1}, {1, 1}, {1, 1}, {9, 9}, {9, 9}, {9, 9}
        });
        Centroid[] dupStart = {
            new Centroid(new double[] {1, 1}),
            new Centroid(new double[] {9, 9})
        };
        KMeansResult seqDup = new SequentialKMeans(
                new KMeansConfig(2, 15, 1e-9, 1L, 1)).fit(dupData, dupStart);
        boolean dupMatch = true;
        for (int threshold : new int[] {1, 2}) {
            try (ParallelKMeans parRunner = new ParallelKMeans(
                    new KMeansConfig(2, 15, 1e-9, 1L, threshold))) {
                KMeansResult parDup = parRunner.fit(dupData, dupStart);
                if (!sameAssignments(seqDup.getAssignments(), parDup.getAssignments())
                        || Math.abs(parDup.getSse()) > 1e-9) {
                    dupMatch = false;
                    break;
                }
            }
        }
        check(
            dupMatch,
            "Duplicate points final assignment and SSE=0 match Sequential at thresholds 1 and 2"
        );

        Point[] identicalData = points(new double[][] {
            {3, 3}, {3, 3}, {3, 3}, {3, 3}, {3, 3}, {3, 3}
        });
        KMeansResult seqIdent = new SequentialKMeans(
                new KMeansConfig(3, 10, 1e-9, 4L, 1)).fit(identicalData);
        boolean identMatch = true;
        for (int threshold : new int[] {1, 2}) {
            try (ParallelKMeans parRunner = new ParallelKMeans(
                    new KMeansConfig(3, 10, 1e-9, 4L, threshold))) {
                KMeansResult parIdent = parRunner.fit(identicalData);
                if (!sameAssignments(seqIdent.getAssignments(), parIdent.getAssignments())
                        || seqIdent.getEmptyClusterUpdates() != parIdent.getEmptyClusterUpdates()
                        || Math.abs(parIdent.getSse()) > 1e-9) {
                    identMatch = false;
                    break;
                }
            }
        }
        check(
            identMatch,
            "All-identical points final assignment and SSE=0 match Sequential at thresholds 1 and 2"
        );
    }

    private static void testTieBreakingAndFlatSumsIndexing() {
        Point[] tiedData = points(new double[][] {
            {1, 0}, {1, 0}, {1, 0}, {1, 0}
        });
        Centroid[] tiedStart = {
            new Centroid(new double[] {0, 0}),
            new Centroid(new double[] {2, 0})
        };
        KMeansResult seqTied = new SequentialKMeans(
                new KMeansConfig(2, 1, 1e-12, 1L, 1)).fit(tiedData, tiedStart);
        boolean tieMatch = true;
        for (int threshold : new int[] {1, 2, 1000}) {
            try (ParallelKMeans parRunner = new ParallelKMeans(
                    new KMeansConfig(2, 1, 1e-12, 1L, threshold))) {
                KMeansResult parTied = parRunner.fit(tiedData, tiedStart);
                if (!sameAssignments(parTied.getAssignments(), new int[] {0, 0, 0, 0})
                        || !sameAssignments(seqTied.getAssignments(), parTied.getAssignments())
                        || Math.abs(seqTied.getSse() - parTied.getSse()) > 1e-9) {
                    tieMatch = false;
                    break;
                }
            }
        }
        check(
            tieMatch,
            "Equal-distance tie-breaking selects smallest centroid index across thresholds 1, 2, 1000"
        );

        int k = 4;
        int d = 5;
        double[][] multiDim = new double[40][d];
        for (int i = 0; i < multiDim.length; i++) {
            int c = i % k;
            for (int dim = 0; dim < d; dim++) {
                multiDim[i][dim] = (c + 1) * 100.0 + (dim + 1) * 3.0 + (i / k);
            }
        }
        Point[] flatData = points(multiDim);
        KMeansResult seqFlat = new SequentialKMeans(
                new KMeansConfig(k, 30, 1e-9, 9L, 1)).fit(flatData);
        boolean flatMatch = true;
        for (int threshold : new int[] {1, 2, 1000}) {
            try (ParallelKMeans parRunner = new ParallelKMeans(
                    new KMeansConfig(k, 30, 1e-9, 9L, threshold))) {
                KMeansResult parFlat = parRunner.fit(flatData);
                double tol = Math.max(1e-8, 1e-10 * Math.max(seqFlat.getSse(), parFlat.getSse()));
                if (!sameAssignments(seqFlat.getAssignments(), parFlat.getAssignments())
                        || !sameCentroids(seqFlat.getCentroids(), parFlat.getCentroids())
                        || Math.abs(seqFlat.getSse() - parFlat.getSse()) > tol) {
                    flatMatch = false;
                    break;
                }
            }
        }
        check(
            flatMatch,
            "Flat sums indexing (K=4, D=5) matches Sequential centroids, assignments, and SSE"
        );
    }

    private static void testKMeansPlusPlusCompatibility() {
        Point[] data = points(new double[][] {
            {0, 0}, {0, 1}, {1, 0}, {1, 1},
            {30, 0}, {30, 1}, {31, 0}, {31, 1},
            {60, 60}, {60, 61}, {61, 60}, {61, 61}
        });
        KMeansConfig config = new KMeansConfig(
                3, 40, 1e-9, 19L, 2, KMeansConfig.InitMethod.KMEANS_PLUS_PLUS);

        SequentialKMeans sequential = new SequentialKMeans(config);
        try (ParallelKMeans parallel = new ParallelKMeans(config)) {
            Centroid[] seqInit = sequential.initialCentroids(data);
            Centroid[] parInit = parallel.initialCentroids(data);
            check(sameCentroids(seqInit, parInit),
                    "K-Means++ initialCentroids match between Sequential and Parallel");

            KMeansResult seqRes = sequential.fit(data);
            KMeansResult parRes = parallel.fit(data);
            check(
                sameAssignments(seqRes.getAssignments(), parRes.getAssignments())
                && sameCentroids(seqRes.getCentroids(), parRes.getCentroids())
                && seqRes.getIterations() == parRes.getIterations()
                && seqRes.isConverged() == parRes.isConverged()
                && Math.abs(seqRes.getSse() - parRes.getSse()) < 1e-9,
                "K-Means++ fit(data) matches identically between Sequential and Parallel"
            );
        }

        Point[] identical = points(new double[][] {
            {7, 7}, {7, 7}, {7, 7}, {7, 7}, {7, 7}
        });
        KMeansConfig identicalConfig = new KMeansConfig(
                3, 10, 1e-9, 5L, 1, KMeansConfig.InitMethod.KMEANS_PLUS_PLUS);
        KMeansResult seqIdent = new SequentialKMeans(identicalConfig).fit(identical);
        try (ParallelKMeans parIdentRunner = new ParallelKMeans(identicalConfig)) {
            KMeansResult parIdent = parIdentRunner.fit(identical);
            check(
                sameAssignments(seqIdent.getAssignments(), parIdent.getAssignments())
                && sameCentroids(seqIdent.getCentroids(), parIdent.getCentroids())
                && Math.abs(parIdent.getSse()) < 1e-9,
                "K-Means++ on all-identical points matches between Sequential and Parallel"
            );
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
