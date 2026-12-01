package kmeans;

/**
 * Direct checks for {@link SequentialKMeans}. This is Member 1's verification
 * harness, not the team's test suite. Member 4 can replace it.
 *
 * <p>Run after compiling both sources onto the same classpath:
 * {@code java -cp out kmeans.SequentialKMeansSelfCheck}
 */
public final class SequentialKMeansSelfCheck {

    private static int failures = 0;

    public static void main(String[] args) {
        testSeparatedGroups();
        testNearestCentroidAssignment();
        testCentroidMean();
        testKEqualsOne();
        testConvergenceOnStableData();
        testMaximumIterationStop();
        testEmptyCluster();
        testDuplicatePoints();
        testKGreaterThanPointCount();
        testInvalidK();
        testEmptyDataset();
        testNullInput();
        testInvalidDimensions();
        testReproducibleSeed();
        testFiniteCentroids();
        testInvalidToleranceAndIterations();
        testNonFiniteCoordinates();
        testClosingAssignmentMatchesFinalCentroids();
        testToleranceBoundary();
        testSquaredDistanceAndEveryCentroid();
        testKGreaterThanUniqueCoordinates();
        testSseMatchesFinalAssignments();

        if (failures > 0) {
            System.out.println("FAILED " + failures + " check(s)");
            System.exit(1);
        }
        System.out.println("ALL CHECKS PASSED");
    }

    private static void testSeparatedGroups() {
        double[][] data = {
                {0, 0}, {0, 1}, {1, 0}, {1, 1},
                {10, 10}, {10, 11}, {11, 10}, {11, 11}
        };
        double[][] start = {{0, 0}, {10, 10}};
        SequentialKMeans.Result result = model(2, 50, 1e-9).fit(data, start);

        boolean split = samePoint(result.getCentroids()[0], 0.5, 0.5)
                && samePoint(result.getCentroids()[1], 10.5, 10.5);
        check(split, "TEST 1 two separated groups reach (0.5,0.5) and (10.5,10.5)");
        check(result.isConverged(), "TEST 1 converged");
        check(Math.abs(result.getSse() - 4.0) < 1e-9,
                "TEST 1 SSE is 4 (each corner sits 0.5 from the mean), got " + result.getSse());
        int[] counts = counts(result.getAssignments(), 2);
        check(counts[0] == 4 && counts[1] == 4, "TEST 1 each group has 4 points");
    }

    private static void testNearestCentroidAssignment() {
        double[][] centroids = {{0, 0}, {2, 0}};
        check(SequentialKMeans.nearestCentroid(new double[] {1, 0}, centroids) == 0,
                "TEST 2 equal distance uses the smaller cluster index");
        check(SequentialKMeans.nearestCentroid(new double[] {1.6, 0}, centroids) == 1,
                "TEST 2 point nearer the second centroid is assigned to it");

        double[][] data = {{1, 0}, {1, 0}};
        SequentialKMeans.Result result = model(2, 1, 1e-9).fit(data, centroids);
        check(result.getAssignments()[0] == 0 && result.getAssignments()[1] == 0,
                "TEST 2 fit assigns the tied points to cluster 0");
    }

    private static void testCentroidMean() {
        double[][] data = {{0, 0}, {0, 2}, {10, 0}, {10, 4}};
        double[][] start = {{0, 0}, {10, 0}};
        SequentialKMeans.Result result = model(2, 1, 1e-12).fit(data, start);
        check(samePoint(result.getCentroids()[0], 0, 1),
                "TEST 3 first centroid becomes the mean (0,1)");
        check(samePoint(result.getCentroids()[1], 10, 2),
                "TEST 3 second centroid becomes the mean (10,2)");
        check(result.getAssignments()[0] == 0 && result.getAssignments()[1] == 0
                        && result.getAssignments()[2] == 1 && result.getAssignments()[3] == 1,
                "TEST 3 assignment matches the nearest start centroid");
    }

    private static void testKEqualsOne() {
        double[][] data = {{0, 0}, {3, 0}, {0, 3}};
        SequentialKMeans.Result result = model(1, 20, 1e-9).fit(data);
        check(samePoint(result.getCentroids()[0], 1, 1), "TEST 4 K=1 centroid is the mean (1,1)");
        check(result.getAssignments()[0] == 0
                        && result.getAssignments()[1] == 0
                        && result.getAssignments()[2] == 0,
                "TEST 4 every point is in cluster 0");
        check(Math.abs(result.getSse() - 12.0) < 1e-9, "TEST 4 SSE is 12, got " + result.getSse());
        check(result.isConverged(), "TEST 4 converged");
    }

    private static void testConvergenceOnStableData() {
        double[][] data = {{0, 0}, {0, 2}, {10, 0}, {10, 2}};
        double[][] means = {{0, 1}, {10, 1}};
        SequentialKMeans.Result result = model(2, 20, 1e-9).fit(data, means);
        check(result.isConverged(), "TEST 5 already-stable data converges");
        check(result.getIterations() == 1, "TEST 5 stops on the first cycle, got " + result.getIterations());
        check(samePoint(result.getCentroids()[0], 0, 1)
                        && samePoint(result.getCentroids()[1], 10, 1),
                "TEST 5 centroids stay at the means");
    }

    private static void testMaximumIterationStop() {
        double[][] data = {{0, 0}, {10, 0}, {0, 10}, {10, 10}};
        double[][] start = {{0, 0}, {10, 0}};
        SequentialKMeans.Result limited = model(2, 1, 1e-9).fit(data, start);
        check(!limited.isConverged(), "TEST 6 one iteration is not convergence");
        check(limited.getIterations() == 1, "TEST 6 iterations executed is 1");
        check(samePoint(limited.getCentroids()[0], 0, 5)
                        && samePoint(limited.getCentroids()[1], 10, 5),
                "TEST 6 centroids moved to (0,5) and (10,5)");

        SequentialKMeans.Result full = model(2, 20, 1e-9).fit(data, start);
        check(full.isConverged(), "TEST 6 the same start converges when more iterations are allowed");
        check(full.getIterations() == 2, "TEST 6 stable assignments occur on cycle 2, got "
                + full.getIterations());
    }

    private static void testEmptyCluster() {
        double[][] data = {{0, 0}, {0, 2}, {10, 0}, {10, 2}};
        double[][] start = {{0, 1}, {5, 5}, {10, 1}};
        SequentialKMeans.Result result = model(3, 5, 1e-9).fit(data, start);
        check(result.getEmptyClusterUpdates() >= 1, "TEST 7 empty-cluster rule ran");
        check(samePoint(result.getCentroids()[1], 5, 5),
                "TEST 7 empty centroid stays at (5,5)");
        check(samePoint(result.getCentroids()[0], 0, 1)
                        && samePoint(result.getCentroids()[2], 10, 1),
                "TEST 7 occupied centroids are the group means");
        check(finiteResult(result), "TEST 7 no NaN or infinite centroid");
        boolean noneInEmptyCluster = true;
        for (int assignment : result.getAssignments()) {
            if (assignment != 0 && assignment != 2) {
                noneInEmptyCluster = false;
            }
        }
        check(noneInEmptyCluster, "TEST 7 no point is placed in the empty cluster");
    }

    private static void testDuplicatePoints() {
        double[][] data = {{1, 1}, {1, 1}, {5, 5}, {5, 5}};
        double[][] start = {{1, 1}, {5, 5}};
        SequentialKMeans.Result result = model(2, 10, 1e-9).fit(data, start);
        check(result.getSse() == 0.0, "TEST 8 duplicate pairs have SSE 0");
        check(result.getAssignments()[0] == 0 && result.getAssignments()[1] == 0
                        && result.getAssignments()[2] == 1 && result.getAssignments()[3] == 1,
                "TEST 8 identical points share a cluster");

        SequentialKMeans.Result extra = model(3, 5, 1e-9).fit(data, new double[][] {
                {1, 1}, {5, 5}, {9, 9}
        });
        check(extra.getEmptyClusterUpdates() >= 1,
                "TEST 8 K greater than the number of distinct coordinates keeps an empty cluster");
        check(finiteResult(extra), "TEST 8 duplicate run stays finite");
        check(extra.getAssignments().length == data.length, "TEST 8 one assignment per point");
    }

    private static void testKGreaterThanPointCount() {
        double[][] data = {{0, 0}, {1, 1}};
        expect(
                IllegalArgumentException.class,
                new Runnable() {
                    public void run() {
                        model(3, 10, 1e-6).fit(data);
                    }
                },
                "TEST 9 K greater than the number of points is rejected");
    }

    private static void testInvalidK() {
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                model(0, 10, 1e-6);
            }
        }, "TEST 10 K = 0 is rejected");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                model(-2, 10, 1e-6);
            }
        }, "TEST 10 negative K is rejected");
    }

    private static void testEmptyDataset() {
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                model(1, 10, 1e-6).fit(new double[0][]);
            }
        }, "TEST 11 empty dataset is rejected");
    }

    private static void testNullInput() {
        expect(NullPointerException.class, new Runnable() {
            public void run() {
                model(1, 10, 1e-6).fit(null);
            }
        }, "TEST 12 null dataset is rejected");
        expect(NullPointerException.class, new Runnable() {
            public void run() {
                model(1, 10, 1e-6).fit(new double[][] {null});
            }
        }, "TEST 12 null point is rejected");
    }

    private static void testInvalidDimensions() {
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                model(1, 10, 1e-6).fit(new double[][] {{0, 0}, {1}});
            }
        }, "TEST 13 mismatched point dimensions are rejected");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                model(1, 10, 1e-6).fit(new double[][] {new double[0]});
            }
        }, "TEST 13 zero-dimension points are rejected");
        double[][] data = {{0, 0, 0}, {1, 1, 1}};
        SequentialKMeans.Result result = model(1, 10, 1e-9).fit(data);
        check(result.getCentroids()[0].length == 3, "TEST 13 three-dimensional data is accepted");
        check(samePoint3(result.getCentroids()[0], 0.5, 0.5, 0.5),
                "TEST 13 3D centroid is the coordinate-wise mean");
    }

    private static void testReproducibleSeed() {
        double[][] data = new double[8][2];
        for (int i = 0; i < data.length; i++) {
            data[i][0] = i;
            data[i][1] = i * 2;
        }
        double[][] first = model(3, 10, 1e-6, 42L).initialCentroids(data);
        double[][] second = model(3, 10, 1e-6, 42L).initialCentroids(data);
        check(sameMatrix(first, second), "TEST 14 same seed reproduces the initial centroids");

        boolean rowsComeFromData = true;
        for (int c = 0; c < first.length; c++) {
            if (!rowInData(first[c], data)) {
                rowsComeFromData = false;
            }
        }
        check(rowsComeFromData, "TEST 14 each initial centroid is a dataset row");
        check(distinctRows(first), "TEST 14 initial centroids use distinct row indices");

        double[][] otherSeed = model(3, 10, 1e-6, 99L).initialCentroids(data);
        check(!sameMatrix(first, otherSeed), "TEST 14 a different seed changes the sample");

        SequentialKMeans.Result fromSeed = model(3, 10, 1e-6, 42L).fit(data);
        SequentialKMeans.Result fromExplicit = model(3, 10, 1e-6, 99L).fit(data, first);
        check(sameMatrix(fromSeed.getCentroids(), fromExplicit.getCentroids())
                        && sameAssignments(fromSeed.getAssignments(), fromExplicit.getAssignments()),
                "TEST 14 fit(data, initialCentroids) matches the seeded run");
    }

    private static void testFiniteCentroids() {
        double[][] data = {
                {0, 0}, {0, 1}, {1, 0}, {1, 1},
                {10, 10}, {10, 11}, {11, 10}, {11, 11}
        };
        SequentialKMeans.Result result = model(2, 50, 1e-9, 7L).fit(data);
        check(finiteResult(result), "TEST 15 centroids and SSE are finite");
        check(result.getAssignments().length == data.length, "TEST 15 one assignment per point");
        for (int assignment : result.getAssignments()) {
            if (assignment < 0 || assignment >= 2) {
                check(false, "TEST 15 assignment index out of range: " + assignment);
                return;
            }
        }
        check(true, "TEST 15 every assignment index is valid");
    }

    private static void testInvalidToleranceAndIterations() {
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                model(1, 10, -0.1);
            }
        }, "negative tolerance is rejected");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                model(1, 10, Double.NaN);
            }
        }, "NaN tolerance is rejected");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                model(1, 0, 1e-6);
            }
        }, "maxIterations of 0 is rejected");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                model(1, -5, 1e-6);
            }
        }, "negative maxIterations is rejected");
    }

    /**
     * One update moves the second centroid from 1 to 5.5. The point at 1 was
     * assigned to that centroid before the move, but 1 is closer to the final
     * centroid at 0 than to 5.5. The returned label must follow the final centroid.
     */
    private static void testClosingAssignmentMatchesFinalCentroids() {
        double[][] data = {{0}, {1}, {10}};
        double[][] start = {{0}, {1}};
        SequentialKMeans.Result result = model(2, 1, 1e-12).fit(data, start);
        check(!result.isConverged(), "closing assign: iteration limit still reported");
        check(result.getIterations() == 1, "closing assign: one update cycle");
        check(Math.abs(result.getCentroids()[0][0] - 0.0) < 1e-12
                        && Math.abs(result.getCentroids()[1][0] - 5.5) < 1e-12,
                "closing assign: centroids stay the means of the pre-close partition, (0) and (5.5)");
        check(result.getAssignments()[0] == 0
                        && result.getAssignments()[1] == 0
                        && result.getAssignments()[2] == 1,
                "closing assign: point 1 moves to the nearer final centroid");
        check(labelsMatchNearest(data, result),
                "closing assign: every label is the nearest final centroid");
        check(Math.abs(result.getSse() - 21.25) < 1e-9,
                "closing assign: SSE uses the new labels, got " + result.getSse());
    }

    private static void testToleranceBoundary() {
        double[][] data = {{0, 0}, {10, 0}, {0, 10}, {10, 10}};
        double[][] start = {{0, 0}, {10, 0}};
        SequentialKMeans.Result loose = model(2, 10, 5.0 + 1e-9).fit(data, start);
        check(loose.isConverged() && loose.getIterations() == 1,
                "movement 5 is below tolerance 5+1e-9, stop after cycle 1, got iterations "
                        + loose.getIterations() + " converged=" + loose.isConverged());
        SequentialKMeans.Result tight = model(2, 10, 5.0).fit(data, start);
        check(tight.isConverged() && tight.getIterations() == 2,
                "movement 5 is not below tolerance 5, stop on stable assignments at cycle 2, got "
                        + tight.getIterations());
        check(labelsMatchNearest(data, tight), "tolerance run labels match final centroids");
    }

    private static void testSquaredDistanceAndEveryCentroid() {
        double distance = SequentialKMeans.squaredEuclidean(new double[] {1, 2}, new double[] {4, 6});
        check(Math.abs(distance - 25.0) < 1e-12, "squared Euclidean (1,2) to (4,6) is 25");
        double[][] centroids = {{0, 0}, {0, 10}, {5, 0}};
        int nearest = SequentialKMeans.nearestCentroid(new double[] {4, 0}, centroids);
        check(nearest == 2, "nearest search inspects later centroids, got " + nearest);
    }

    private static void testKGreaterThanUniqueCoordinates() {
        double[][] data = {{4, 4}, {4, 4}, {4, 4}, {4, 4}, {4, 4}};
        SequentialKMeans.Result result = model(3, 5, 1e-9, 3L).fit(data);
        check(result.getCentroids().length == 3, "K above the unique-coordinate count still returns K centroids");
        check(result.getEmptyClusterUpdates() >= 1, "ties leave clusters empty and the old centroid is kept");
        check(finiteResult(result), "identical coordinates stay finite");
        check(labelsMatchNearest(data, result), "identical coordinates: labels match final centroids");
        int occupied = 0;
        for (int assignment : result.getAssignments()) {
            if (assignment == 0) {
                occupied++;
            }
        }
        check(occupied == data.length, "equal distances all use cluster 0");
    }

    private static void testSseMatchesFinalAssignments() {
        double[][] data = {
                {0, 0}, {0, 1}, {1, 0}, {1, 1},
                {10, 10}, {10, 11}, {11, 10}, {11, 11}
        };
        SequentialKMeans.Result result = model(2, 50, 1e-9, 7L).fit(data);
        double recomputed = 0.0;
        int[] labels = result.getAssignments();
        double[][] centroids = result.getCentroids();
        for (int i = 0; i < data.length; i++) {
            recomputed += SequentialKMeans.squaredEuclidean(data[i], centroids[labels[i]]);
        }
        check(Math.abs(recomputed - result.getSse()) < 1e-9,
                "SSE equals the sum of squared distances to the assigned final centroids");
        check(labelsMatchNearest(data, result), "SSE run: every point is on its nearest final centroid");
        check(meansMatchAssignments(data, result),
                "after convergence, each centroid is the mean of its returned points");
    }

    private static void testNonFiniteCoordinates() {
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                model(1, 5, 1e-6).fit(new double[][] {{0, Double.NaN}});
            }
        }, "NaN coordinate is rejected");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                model(1, 5, 1e-6).fit(new double[][] {{Double.POSITIVE_INFINITY, 1}});
            }
        }, "infinite coordinate is rejected");
    }

    private static SequentialKMeans model(int k, int maxIterations, double tolerance) {
        return model(k, maxIterations, tolerance, 1L);
    }

    private static SequentialKMeans model(int k, int maxIterations, double tolerance, long seed) {
        return new SequentialKMeans(k, maxIterations, tolerance, seed);
    }

    private static void check(boolean condition, String message) {
        if (condition) {
            System.out.println("PASS: " + message);
        } else {
            failures++;
            System.out.println("FAIL: " + message);
        }
    }

    private static void expect(final Class<?> type, Runnable action, String message) {
        try {
            action.run();
            check(false, message + " (no exception)");
        } catch (RuntimeException ex) {
            check(type.isInstance(ex), message + " (got " + ex.getClass().getSimpleName()
                    + ": " + ex.getMessage() + ")");
        }
    }

    private static boolean samePoint(double[] point, double x, double y) {
        return point.length == 2
                && Math.abs(point[0] - x) < 1e-9
                && Math.abs(point[1] - y) < 1e-9;
    }

    private static boolean samePoint3(double[] point, double x, double y, double z) {
        return point.length == 3
                && Math.abs(point[0] - x) < 1e-9
                && Math.abs(point[1] - y) < 1e-9
                && Math.abs(point[2] - z) < 1e-9;
    }

    private static boolean sameMatrix(double[][] a, double[][] b) {
        if (a.length != b.length) {
            return false;
        }
        for (int i = 0; i < a.length; i++) {
            if (a[i].length != b[i].length) {
                return false;
            }
            for (int j = 0; j < a[i].length; j++) {
                if (Double.compare(a[i][j], b[i][j]) != 0) {
                    return false;
                }
            }
        }
        return true;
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

    private static boolean rowInData(double[] row, double[][] data) {
        for (int i = 0; i < data.length; i++) {
            if (row.length == data[i].length) {
                boolean match = true;
                for (int d = 0; d < row.length; d++) {
                    if (Double.compare(row[d], data[i][d]) != 0) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    return true;
                }
            }
        }
        return false;
    }

    private static boolean distinctRows(double[][] centroids) {
        for (int i = 0; i < centroids.length; i++) {
            for (int j = i + 1; j < centroids.length; j++) {
                boolean same = centroids[i].length == centroids[j].length;
                if (same) {
                    for (int d = 0; d < centroids[i].length; d++) {
                        if (Double.compare(centroids[i][d], centroids[j][d]) != 0) {
                            same = false;
                            break;
                        }
                    }
                }
                if (same) {
                    return false;
                }
            }
        }
        return true;
    }

    private static int[] counts(int[] assignments, int k) {
        int[] counts = new int[k];
        for (int i = 0; i < assignments.length; i++) {
            counts[assignments[i]]++;
        }
        return counts;
    }

    private static boolean labelsMatchNearest(double[][] data, SequentialKMeans.Result result) {
        for (int i = 0; i < data.length; i++) {
            int nearest = SequentialKMeans.nearestCentroid(data[i], result.getCentroids());
            if (nearest != result.getAssignments()[i]) {
                return false;
            }
        }
        return result.getAssignments().length == data.length;
    }

    private static boolean meansMatchAssignments(double[][] data, SequentialKMeans.Result result) {
        int k = result.getCentroids().length;
        int dimensions = data[0].length;
        double[][] sums = new double[k][dimensions];
        int[] counts = new int[k];
        int[] labels = result.getAssignments();
        for (int i = 0; i < data.length; i++) {
            int cluster = labels[i];
            counts[cluster]++;
            for (int d = 0; d < dimensions; d++) {
                sums[cluster][d] += data[i][d];
            }
        }
        for (int c = 0; c < k; c++) {
            if (counts[c] == 0) {
                continue;
            }
            for (int d = 0; d < dimensions; d++) {
                double mean = sums[c][d] / counts[c];
                if (Math.abs(mean - result.getCentroids()[c][d]) > 1e-9) {
                    return false;
                }
            }
        }
        return true;
    }

    private static boolean finiteResult(SequentialKMeans.Result result) {
        if (Double.isNaN(result.getSse()) || Double.isInfinite(result.getSse())) {
            return false;
        }
        double[][] centroids = result.getCentroids();
        for (int c = 0; c < centroids.length; c++) {
            for (int d = 0; d < centroids[c].length; d++) {
                if (Double.isNaN(centroids[c][d]) || Double.isInfinite(centroids[c][d])) {
                    return false;
                }
            }
        }
        return true;
    }
}
