package kmeans;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;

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
        testPointEncapsulation();
        testDatasetLoader();
        testConfigurationAndSharedContract();
        testMultiClusterCoordinateMeans();
        testMultipleEmptyClustersRetainPreviousCentroids();
        testThreeDimensionalMultiClusterUpdate();
        testCountsAndMultiStepCentroidUpdates();
        testKMeansResultDefensiveCopying();
        testClusterRecalculateFromSums();
        testSharedValidationAcrossImplementations();
        testNumericalAndResultEdgeCases();
        testDatasetLoaderExpanded();
        testConfigConstructorAndResultDimensionValidation();
        testKMeansPlusPlusInitialization();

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
        KMeansResult result = model(2, 50, 1e-9).fit(points(data), centroids(start));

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
        Centroid[] centroids = centroids(new double[][] {{0, 0}, {2, 0}});
        check(new Point(new double[] {1, 0}).nearestCentroid(centroids) == 0,
                "TEST 2 equal distance uses the smaller cluster index");
        check(new Point(new double[] {1.6, 0}).nearestCentroid(centroids) == 1,
                "TEST 2 point nearer the second centroid is assigned to it");

        double[][] data = {{1, 0}, {1, 0}};
        KMeansResult result = model(2, 1, 1e-9).fit(points(data), centroids);
        check(result.getAssignments()[0] == 0 && result.getAssignments()[1] == 0,
                "TEST 2 fit assigns the tied points to cluster 0");
    }

    private static void testCentroidMean() {
        double[][] data = {{0, 0}, {0, 2}, {10, 0}, {10, 4}};
        double[][] start = {{0, 0}, {10, 0}};
        KMeansResult result = model(2, 1, 1e-12).fit(points(data), centroids(start));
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
        KMeansResult result = model(1, 20, 1e-9).fit(points(data));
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
        KMeansResult result = model(2, 20, 1e-9).fit(points(data), centroids(means));
        check(result.isConverged(), "TEST 5 already-stable data converges");
        check(result.getIterations() == 1, "TEST 5 stops on the first cycle, got " + result.getIterations());
        check(samePoint(result.getCentroids()[0], 0, 1)
                        && samePoint(result.getCentroids()[1], 10, 1),
                "TEST 5 centroids stay at the means");
    }

    private static void testMaximumIterationStop() {
        double[][] data = {{0, 0}, {10, 0}, {0, 10}, {10, 10}};
        double[][] start = {{0, 0}, {10, 0}};
        KMeansResult limited = model(2, 1, 1e-9).fit(points(data), centroids(start));
        check(!limited.isConverged(), "TEST 6 one iteration is not convergence");
        check(limited.getIterations() == 1, "TEST 6 iterations executed is 1");
        check(samePoint(limited.getCentroids()[0], 0, 5)
                        && samePoint(limited.getCentroids()[1], 10, 5),
                "TEST 6 centroids moved to (0,5) and (10,5)");

        KMeansResult full = model(2, 20, 1e-9).fit(points(data), centroids(start));
        check(full.isConverged(), "TEST 6 the same start converges when more iterations are allowed");
        check(full.getIterations() == 2, "TEST 6 stable assignments occur on cycle 2, got "
                + full.getIterations());
    }

    private static void testEmptyCluster() {
        double[][] data = {{0, 0}, {0, 2}, {10, 0}, {10, 2}};
        double[][] start = {{0, 1}, {5, 5}, {10, 1}};
        KMeansResult result = model(3, 5, 1e-9).fit(points(data), centroids(start));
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
        KMeansResult result = model(2, 10, 1e-9).fit(points(data), centroids(start));
        check(result.getSse() == 0.0, "TEST 8 duplicate pairs have SSE 0");
        check(result.getAssignments()[0] == 0 && result.getAssignments()[1] == 0
                        && result.getAssignments()[2] == 1 && result.getAssignments()[3] == 1,
                "TEST 8 identical points share a cluster");

        KMeansResult extra = model(3, 5, 1e-9).fit(points(data), centroids(new double[][] {
                {1, 1}, {5, 5}, {9, 9}
        }));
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
                        model(3, 10, 1e-6).fit(points(data));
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
                model(1, 10, 1e-6).fit(points(new double[0][]));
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
                model(1, 10, 1e-6).fit(points(new double[][] {null}));
            }
        }, "TEST 12 null point is rejected");
    }

    private static void testInvalidDimensions() {
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                model(1, 10, 1e-6).fit(points(new double[][] {{0, 0}, {1}}));
            }
        }, "TEST 13 mismatched point dimensions are rejected");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                model(1, 10, 1e-6).fit(points(new double[][] {new double[0]}));
            }
        }, "TEST 13 zero-dimension points are rejected");
        double[][] data = {{0, 0, 0}, {1, 1, 1}};
        KMeansResult result = model(1, 10, 1e-9).fit(points(data));
        check(result.getCentroids()[0].getDimensions() == 3, "TEST 13 three-dimensional data is accepted");
        check(samePoint3(result.getCentroids()[0], 0.5, 0.5, 0.5),
                "TEST 13 3D centroid is the coordinate-wise mean");
    }

    private static void testReproducibleSeed() {
        double[][] data = new double[8][2];
        for (int i = 0; i < data.length; i++) {
            data[i][0] = i;
            data[i][1] = i * 2;
        }
        Centroid[] first = model(3, 10, 1e-6, 42L).initialCentroids(points(data));
        Centroid[] second = model(3, 10, 1e-6, 42L).initialCentroids(points(data));
        check(sameCentroids(first, second), "TEST 14 same seed reproduces the initial centroids");

        boolean rowsComeFromData = true;
        for (int c = 0; c < first.length; c++) {
            if (!rowInData(first[c].copyCoordinates(), data)) {
                rowsComeFromData = false;
            }
        }
        check(rowsComeFromData, "TEST 14 each initial centroid is a dataset row");
        check(distinctRows(coordinatesOf(first)), "TEST 14 initial centroids use distinct row indices");

        Centroid[] otherSeed = model(3, 10, 1e-6, 99L).initialCentroids(points(data));
        check(!sameCentroids(first, otherSeed), "TEST 14 a different seed changes the sample");

        KMeansResult fromSeed = model(3, 10, 1e-6, 42L).fit(points(data));
        KMeansResult fromExplicit = model(3, 10, 1e-6, 99L).fit(points(data), first);
        check(sameCentroids(fromSeed.getCentroids(), fromExplicit.getCentroids())
                        && sameAssignments(fromSeed.getAssignments(), fromExplicit.getAssignments()),
                "TEST 14 fit(data, initialCentroids) matches the seeded run");
    }

    private static void testFiniteCentroids() {
        double[][] data = {
                {0, 0}, {0, 1}, {1, 0}, {1, 1},
                {10, 10}, {10, 11}, {11, 10}, {11, 11}
        };
        KMeansResult result = model(2, 50, 1e-9, 7L).fit(points(data));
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
        KMeansResult result = model(2, 1, 1e-12).fit(points(data), centroids(start));
        check(!result.isConverged(), "closing assign: iteration limit still reported");
        check(result.getIterations() == 1, "closing assign: one update cycle");
        check(Math.abs(result.getCentroids()[0].getCoordinate(0) - 0.0) < 1e-12
                        && Math.abs(result.getCentroids()[1].getCoordinate(0) - 5.5) < 1e-12,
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
        KMeansResult loose = model(2, 10, 5.0 + 1e-9).fit(points(data), centroids(start));
        check(loose.isConverged() && loose.getIterations() == 1,
                "movement 5 is below tolerance 5+1e-9, stop after cycle 1, got iterations "
                        + loose.getIterations() + " converged=" + loose.isConverged());
        KMeansResult tight = model(2, 10, 5.0).fit(points(data), centroids(start));
        check(tight.isConverged() && tight.getIterations() == 2,
                "movement 5 is not below tolerance 5, stop on stable assignments at cycle 2, got "
                        + tight.getIterations());
        check(labelsMatchNearest(data, tight), "tolerance run labels match final centroids");
    }

    private static void testSquaredDistanceAndEveryCentroid() {
        double distance = new Point(new double[] {1, 2}).squaredDistanceTo(new Point(new double[] {4, 6}));
        check(Math.abs(distance - 25.0) < 1e-12, "squared Euclidean (1,2) to (4,6) is 25");
        Centroid[] centroids = centroids(new double[][] {{0, 0}, {0, 10}, {5, 0}});
        int nearest = new Point(new double[] {4, 0}).nearestCentroid(centroids);
        check(nearest == 2, "nearest search inspects later centroids, got " + nearest);
    }

    private static void testKGreaterThanUniqueCoordinates() {
        double[][] data = {{4, 4}, {4, 4}, {4, 4}, {4, 4}, {4, 4}};
        KMeansResult result = model(3, 5, 1e-9, 3L).fit(points(data));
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
        KMeansResult result = model(2, 50, 1e-9, 7L).fit(points(data));
        double recomputed = 0.0;
        int[] labels = result.getAssignments();
        Centroid[] centroids = result.getCentroids();
        Point[] observed = points(data);
        for (int i = 0; i < observed.length; i++) {
            recomputed += observed[i].squaredDistanceTo(centroids[labels[i]].asPoint());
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
                model(1, 5, 1e-6).fit(points(new double[][] {{0, Double.NaN}}));
            }
        }, "NaN coordinate is rejected");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                model(1, 5, 1e-6).fit(points(new double[][] {{Double.POSITIVE_INFINITY, 1}}));
            }
        }, "infinite coordinate is rejected");
    }

    private static SequentialKMeans model(int k, int maxIterations, double tolerance) {
        return model(k, maxIterations, tolerance, 1L);
    }

    private static SequentialKMeans model(int k, int maxIterations, double tolerance, long seed) {
        return new SequentialKMeans(new KMeansConfig(k, maxIterations, tolerance, seed));
    }

    private static Point[] points(double[][] data) {
        if (data == null) {
            return null;
        }
        Point[] converted = new Point[data.length];
        for (int i = 0; i < data.length; i++) {
            if (data[i] != null) {
                converted[i] = new Point(data[i]);
            }
        }
        return converted;
    }

    private static Centroid[] centroids(double[][] rows) {
        Centroid[] converted = new Centroid[rows.length];
        for (int i = 0; i < rows.length; i++) {
            converted[i] = new Centroid(rows[i]);
        }
        return converted;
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

    private static boolean samePoint(Centroid centroid, double x, double y) {
        return samePoint(centroid.copyCoordinates(), x, y);
    }

    private static boolean samePoint(double[] point, double x, double y) {
        return point.length == 2
                && Math.abs(point[0] - x) < 1e-9
                && Math.abs(point[1] - y) < 1e-9;
    }

    private static boolean samePoint3(Centroid centroid, double x, double y, double z) {
        return samePoint3(centroid.copyCoordinates(), x, y, z);
    }

    private static boolean samePoint3(double[] point, double x, double y, double z) {
        return point.length == 3
                && Math.abs(point[0] - x) < 1e-9
                && Math.abs(point[1] - y) < 1e-9
                && Math.abs(point[2] - z) < 1e-9;
    }

    private static boolean sameCentroids(Centroid[] a, Centroid[] b) {
        if (a.length != b.length) {
            return false;
        }
        for (int i = 0; i < a.length; i++) {
            if (!sameMatrix(a[i].copyCoordinates(), b[i].copyCoordinates())) {
                return false;
            }
        }
        return true;
    }

    private static boolean sameMatrix(double[] a, double[] b) {
        if (a.length != b.length) {
            return false;
        }
        for (int i = 0; i < a.length; i++) {
            if (Double.compare(a[i], b[i]) != 0) {
                return false;
            }
        }
        return true;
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

    private static boolean labelsMatchNearest(double[][] data, KMeansResult result) {
        for (int i = 0; i < data.length; i++) {
            int nearest = new Point(data[i]).nearestCentroid(result.getCentroids());
            if (nearest != result.getAssignments()[i]) {
                return false;
            }
        }
        return result.getAssignments().length == data.length;
    }

    private static boolean meansMatchAssignments(double[][] data, KMeansResult result) {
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
                if (Math.abs(mean - result.getCentroids()[c].getCoordinate(d)) > 1e-9) {
                    return false;
                }
            }
        }
        return true;
    }

    private static boolean finiteResult(KMeansResult result) {
        if (Double.isNaN(result.getSse()) || Double.isInfinite(result.getSse())) {
            return false;
        }
        Centroid[] centroids = result.getCentroids();
        for (int c = 0; c < centroids.length; c++) {
            for (int d = 0; d < centroids[c].getDimensions(); d++) {
                double coordinate = centroids[c].getCoordinate(d);
                if (Double.isNaN(coordinate) || Double.isInfinite(coordinate)) {
                    return false;
                }
            }
        }
        return true;
    }

    private static double[][] coordinatesOf(Centroid[] centroids) {
        double[][] coordinates = new double[centroids.length][];
        for (int i = 0; i < centroids.length; i++) {
            coordinates[i] = centroids[i].copyCoordinates();
        }
        return coordinates;
    }

    private static void testPointEncapsulation() {
        double[] original = {1, 2};
        Point point = new Point(original);
        original[0] = 99;
        check(point.getCoordinate(0) == 1.0, "changing the input array does not change the point");
        point.copyCoordinates()[1] = 99;
        check(point.getCoordinate(1) == 2.0, "changing a copied array does not change the point");
        Cluster cluster = new Cluster(0, new Centroid(new double[] {0, 0}));
        Cluster.Recalculation update = cluster.recalculate(
                points(new double[][] {{2, 4}, {4, 6}}),
                new int[] {0, 0});
        check(Math.abs(update.getCentroid().getCoordinate(0) - 3.0) < 1e-12
                        && Math.abs(update.getCentroid().getCoordinate(1) - 5.0) < 1e-12,
                "cluster update returns the coordinate-wise mean");
        check(cluster.members(points(new double[][] {{2, 4}, {8, 8}}), new int[] {0, 1}).size() == 1,
                "cluster membership is derived from the assignment array");
    }

    private static void testDatasetLoader() {
        File csv = null;
        File header = null;
        File broken = null;
        try {
            csv = File.createTempFile("kmeans-points", ".csv");
            write(csv, "0,0\n0,1\n1,0\n");
            Point[] loaded = new DatasetLoader().load(csv);
            check(loaded.length == 3 && loaded[1].getCoordinate(1) == 1.0,
                    "dataset loader reads comma-separated numeric rows");

            header = File.createTempFile("kmeans-header", ".csv");
            write(header, "x;y\n4;5\n");
            Point[] withHeader = new DatasetLoader().load(header);
            check(withHeader.length == 1 && withHeader[0].getCoordinate(0) == 4.0,
                    "dataset loader skips a non-numeric header and accepts semicolons");

            broken = File.createTempFile("kmeans-broken", ".csv");
            write(broken, "1,2\n3\n");
            try {
                new DatasetLoader().load(broken);
                check(false, "dataset loader rejects inconsistent dimensions");
            } catch (IllegalArgumentException ex) {
                check(ex.getMessage().indexOf("dimension") >= 0,
                        "dataset loader reports inconsistent dimensions");
            }
            try {
                new DatasetLoader().load(new File(broken.getParentFile(), "missing-kmeans-file.csv"));
                check(false, "dataset loader rejects a missing file");
            } catch (IOException ex) {
                check(true, "dataset loader reports a missing file");
            }
        } catch (IOException ex) {
            check(false, "dataset loader checks could not be prepared: " + ex.getMessage());
        } finally {
            if (csv != null) {
                csv.delete();
            }
            if (header != null) {
                header.delete();
            }
            if (broken != null) {
                broken.delete();
            }
        }
    }

    private static void testConfigurationAndSharedContract() {
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                new KMeansConfig(1, 5, 1e-6, 1L, 0);
            }
        }, "parallel threshold below 1 is rejected");

        double[][] data = {{0, 0}, {0, 1}, {1, 0}, {1, 1}, {10, 10}, {10, 11}, {11, 10}, {11, 11}};
        KMeans first = new SequentialKMeans(new KMeansConfig(2, 30, 1e-9, 7L, 10));
        KMeans second = new SequentialKMeans(new KMeansConfig(2, 30, 1e-9, 7L, 5000));
        KMeansResult a = first.fit(points(data));
        KMeansResult b = second.fit(points(data));
        check(first.getConfig().getParallelThreshold() == 10
                        && second.getConfig().getParallelThreshold() == 5000,
                "the parallel threshold is stored for Member 2");
        check(sameCentroids(a.getCentroids(), b.getCentroids())
                        && sameAssignments(a.getAssignments(), b.getAssignments()),
                "the sequential algorithm ignores the parallel threshold");
        check(a.getIterations() >= 1 && a.getAssignments().length == data.length,
                "the shared KMeans contract returns labels for every point");
    }

    private static void testMultiClusterCoordinateMeans() {
        double[][] data = {
                {-2, 0}, {-1, 3}, {0, 0},
                {10, 10}, {12, 14},
                {30, -4}, {32, -2}, {34, 0}, {36, 2}
        };
        double[][] start = {{0, 0}, {10, 10}, {32, 0}};
        KMeansResult result = model(3, 20, 1e-9).fit(points(data), centroids(start));

        check(result.isConverged() && result.getIterations() == 2,
                "multi-cluster coordinate means converge in 2 cycles, got iterations="
                        + result.getIterations() + " converged=" + result.isConverged());
        check(result.getEmptyClusterUpdates() == 0,
                "multi-cluster coordinate means have no empty clusters");
        check(samePoint(result.getCentroids()[0], -1.0, 1.0)
                        && samePoint(result.getCentroids()[1], 11.0, 12.0)
                        && samePoint(result.getCentroids()[2], 33.0, -1.0),
                "multi-cluster centroids equal exact coordinate-wise means");
        check(sameAssignments(result.getAssignments(), new int[] {0, 0, 0, 1, 1, 2, 2, 2, 2}),
                "multi-cluster assignments match expected clusters");
        int[] clusterCounts = counts(result.getAssignments(), 3);
        check(clusterCounts[0] == 3 && clusterCounts[1] == 2 && clusterCounts[2] == 4,
                "multi-cluster counts are 3, 2, and 4");
        check(Math.abs(result.getSse() - 58.0) < 1e-9,
                "multi-cluster SSE equals 58.0, got " + result.getSse());
    }

    private static void testMultipleEmptyClustersRetainPreviousCentroids() {
        double[][] data = {{0, 0}, {0, 2}, {10, 0}, {10, 2}};
        double[][] start = {{0, 0}, {5, 5}, {10, 0}, {20, 20}};
        KMeansResult result = model(4, 10, 1e-9).fit(points(data), centroids(start));

        check(result.isConverged() && result.getIterations() == 2,
                "multiple empty clusters converge in 2 cycles");
        check(result.getEmptyClusterUpdates() == 4,
                "two empty clusters across two cycles record 4 empty updates, got "
                        + result.getEmptyClusterUpdates());
        check(samePoint(result.getCentroids()[0], 0.0, 1.0)
                        && samePoint(result.getCentroids()[1], 5.0, 5.0)
                        && samePoint(result.getCentroids()[2], 10.0, 1.0)
                        && samePoint(result.getCentroids()[3], 20.0, 20.0),
                "both empty clusters retain their previous centroids while occupied clusters update");
        int[] clusterCounts = counts(result.getAssignments(), 4);
        check(clusterCounts[0] == 2 && clusterCounts[1] == 0
                        && clusterCounts[2] == 2 && clusterCounts[3] == 0,
                "empty clusters have count 0 and occupied clusters have count 2");
        check(Math.abs(result.getSse() - 4.0) < 1e-9,
                "multiple empty clusters SSE equals 4.0, got " + result.getSse());
    }

    private static void testThreeDimensionalMultiClusterUpdate() {
        double[][] data = {
                {1, 2, 3}, {3, 4, 5}, {5, 6, 7},
                {-10, 0, 2}, {-12, 4, 6},
                {20, -10, 0}, {22, -6, 3}, {24, -2, 6}, {26, 2, 11}
        };
        double[][] start = {{1, 2, 3}, {-10, 0, 2}, {20, -10, 0}};
        KMeansResult result = model(3, 20, 1e-9).fit(points(data), centroids(start));

        check(result.isConverged() && result.getIterations() == 2,
                "3D multi-cluster run converges in 2 cycles");
        check(result.getCentroids()[0].getDimensions() == 3
                        && result.getCentroids()[1].getDimensions() == 3
                        && result.getCentroids()[2].getDimensions() == 3,
                "3D multi-cluster centroids all have 3 dimensions");
        check(samePoint3(result.getCentroids()[0], 3.0, 4.0, 5.0)
                        && samePoint3(result.getCentroids()[1], -11.0, 2.0, 4.0)
                        && samePoint3(result.getCentroids()[2], 23.0, -4.0, 5.0),
                "3D multi-cluster centroids equal exact 3D coordinate-wise means");
        check(sameAssignments(result.getAssignments(), new int[] {0, 0, 0, 1, 1, 2, 2, 2, 2}),
                "3D multi-cluster assignments match expected clusters");
        int[] clusterCounts = counts(result.getAssignments(), 3);
        check(clusterCounts[0] == 3 && clusterCounts[1] == 2 && clusterCounts[2] == 4,
                "3D multi-cluster counts are 3, 2, and 4");
        check(Math.abs(result.getSse() - 208.0) < 1e-9,
                "3D multi-cluster SSE equals 208.0, got " + result.getSse());
    }

    private static void testCountsAndMultiStepCentroidUpdates() {
        double[][] data = {{-10, 0}, {-10, 0}, {2, 0}, {4, 0}, {4, 0}};
        double[][] start = {{0, 0}, {6, 0}};

        KMeansResult afterOne = model(2, 1, 1e-9).fit(points(data), centroids(start));
        check(!afterOne.isConverged() && afterOne.getIterations() == 1,
                "multi-step update after 1 cycle stops at maxIterations=1");
        check(samePoint(afterOne.getCentroids()[0], -6.0, 0.0)
                        && samePoint(afterOne.getCentroids()[1], 4.0, 0.0),
                "after 1 cycle centroids reflect 3-point and 2-point means (-6,0) and (4,0)");
        int[] afterOneCounts = counts(afterOne.getAssignments(), 2);
        check(afterOneCounts[0] == 2 && afterOneCounts[1] == 3,
                "closing assignment after cycle 1 shifts middle point to cluster 1 (counts 2, 3)");

        KMeansResult afterTwo = model(2, 2, 1e-9).fit(points(data), centroids(start));
        check(!afterTwo.isConverged() && afterTwo.getIterations() == 2,
                "multi-step update after 2 cycles stops at maxIterations=2");
        check(samePoint(afterTwo.getCentroids()[0], -10.0, 0.0)
                        && samePoint(afterTwo.getCentroids()[1], 10.0 / 3.0, 0.0),
                "after 2 cycles centroids reflect updated 2-point and 3-point means (-10,0) and (10/3,0)");

        KMeansResult converged = model(2, 10, 1e-9).fit(points(data), centroids(start));
        check(converged.isConverged() && converged.getIterations() == 3,
                "multi-step update converges on cycle 3, got " + converged.getIterations());
        check(samePoint(converged.getCentroids()[0], -10.0, 0.0)
                        && samePoint(converged.getCentroids()[1], 10.0 / 3.0, 0.0),
                "converged multi-step centroids match (-10,0) and (10/3,0)");
        check(sameAssignments(converged.getAssignments(), new int[] {0, 0, 1, 1, 1}),
                "converged multi-step assignments match {0,0,1,1,1}");
        int[] convergedCounts = counts(converged.getAssignments(), 2);
        check(convergedCounts[0] == 2 && convergedCounts[1] == 3,
                "converged multi-step counts are 2 and 3");
        check(Math.abs(converged.getSse() - (8.0 / 3.0)) < 1e-9,
                "converged multi-step SSE equals 8/3, got " + converged.getSse());
    }

    private static void testKMeansResultDefensiveCopying() {
        double[] rawCoords0 = {0.0, 0.0};
        double[] rawCoords1 = {10.0, 10.0};
        Centroid[] inputCentroids = {new Centroid(rawCoords0), new Centroid(rawCoords1)};
        int[] inputAssignments = {0, 0, 1, 1};

        KMeansResult constructed = new KMeansResult(
                inputCentroids, inputAssignments, 2, true, 4.0, 0);

        rawCoords0[0] = 999.0;
        rawCoords1[1] = -999.0;
        inputCentroids[0] = new Centroid(new double[] {42.0, 42.0});
        inputAssignments[0] = 1;
        inputAssignments[2] = 0;

        check(samePoint(constructed.getCentroids()[0], 0.0, 0.0)
                        && samePoint(constructed.getCentroids()[1], 10.0, 10.0),
                "KMeansResult constructor defensively copies input centroid array and coordinates");
        check(sameAssignments(constructed.getAssignments(), new int[] {0, 0, 1, 1}),
                "KMeansResult constructor defensively copies input assignments array");

        int[] returnedAssignments = constructed.getAssignments();
        returnedAssignments[0] = 99;
        returnedAssignments[3] = 99;
        check(sameAssignments(constructed.getAssignments(), new int[] {0, 0, 1, 1}),
                "mutating array returned by getAssignments() does not alter stored assignments");

        Centroid[] returnedCentroids = constructed.getCentroids();
        returnedCentroids[0] = new Centroid(new double[] {77.0, 77.0});
        returnedCentroids[1] = null;
        check(samePoint(constructed.getCentroids()[0], 0.0, 0.0)
                        && samePoint(constructed.getCentroids()[1], 10.0, 10.0),
                "mutating array returned by getCentroids() does not alter stored centroids");

        double[] copiedCentroidCoords = constructed.getCentroids()[0].copyCoordinates();
        copiedCentroidCoords[0] = 555.0;
        check(samePoint(constructed.getCentroids()[0], 0.0, 0.0),
                "mutating copied centroid coordinates does not alter centroid");

        double[][] data = {{0, 0}, {0, 2}, {10, 0}, {10, 2}};
        Centroid[] supplied = centroids(new double[][] {{0, 0}, {10, 0}});
        KMeansResult fitResult = model(2, 10, 1e-9).fit(points(data), supplied);
        supplied[0] = new Centroid(new double[] {100, 100});
        int[] fitAssignments = fitResult.getAssignments();
        fitAssignments[0] = 1;
        check(samePoint(fitResult.getCentroids()[0], 0.0, 1.0)
                        && sameAssignments(fitResult.getAssignments(), new int[] {0, 0, 1, 1}),
                "fit result stays isolated from later mutations to supplied centroids and returned labels");
    }

    private static void testClusterRecalculateFromSums() {
        Cluster cluster = new Cluster(1, new Centroid(new double[] {1.0, 2.0}));

        Cluster.Recalculation updated = cluster.recalculateFromSums(new double[] {9.0, 12.0}, 3);
        check(!updated.isEmpty() && updated.getCount() == 3,
                "Cluster.recalculateFromSums records non-empty count");
        check(samePoint(updated.getCentroid(), 3.0, 4.0),
                "Cluster.recalculateFromSums computes coordinate-wise mean (3,4)");
        check(Math.abs(updated.getMovement() - Math.hypot(2.0, 2.0)) < 1e-12,
                "Cluster.recalculateFromSums computes Euclidean movement");

        Cluster.Recalculation empty = cluster.recalculateFromSums(new double[] {0.0, 0.0}, 0);
        check(empty.isEmpty() && empty.getCount() == 0 && empty.getMovement() == 0.0,
                "Cluster.recalculateFromSums handles empty cluster without dividing by zero");
        check(samePoint(empty.getCentroid(), 1.0, 2.0),
                "Cluster.recalculateFromSums retains previous centroid when count is zero");

        expect(NullPointerException.class, new Runnable() {
            public void run() {
                cluster.recalculateFromSums(null, 1);
            }
        }, "Cluster.recalculateFromSums rejects null sums");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                cluster.recalculateFromSums(new double[] {1.0}, 1);
            }
        }, "Cluster.recalculateFromSums rejects mismatched sum dimensions");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                cluster.recalculateFromSums(new double[] {1.0, 2.0}, -1);
            }
        }, "Cluster.recalculateFromSums rejects negative count");
        expect(NullPointerException.class, new Runnable() {
            public void run() {
                cluster.members(new Point[] {null}, new int[] {1});
            }
        }, "Cluster.members rejects null point assigned to cluster");
    }

    private static void testSharedValidationAcrossImplementations() {
        final Point[] validData = points(new double[][] {{0, 0}, {1, 1}});
        final KMeans seq = model(2, 10, 1e-9);
        final KMeans par = new ParallelKMeans(new KMeansConfig(2, 10, 1e-9, 1L, 1));

        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                seq.fit(validData, centroids(new double[][] {{0, 0}}));
            }
        }, "SequentialKMeans rejects wrong supplied centroid count");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                par.fit(validData, centroids(new double[][] {{0, 0}}));
            }
        }, "ParallelKMeans rejects wrong supplied centroid count");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                seq.fit(validData, centroids(new double[][] {{0, 0, 0}, {1, 1, 1}}));
            }
        }, "SequentialKMeans rejects mismatched supplied centroid dimensions");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                par.fit(validData, centroids(new double[][] {{0, 0, 0}, {1, 1, 1}}));
            }
        }, "ParallelKMeans rejects mismatched supplied centroid dimensions");
        expect(NullPointerException.class, new Runnable() {
            public void run() {
                seq.fit(validData, new Centroid[] {new Centroid(new double[] {0, 0}), null});
            }
        }, "SequentialKMeans rejects null supplied centroid element");
        expect(NullPointerException.class, new Runnable() {
            public void run() {
                par.fit(validData, new Centroid[] {new Centroid(new double[] {0, 0}), null});
            }
        }, "ParallelKMeans rejects null supplied centroid element");
    }

    private static void testNumericalAndResultEdgeCases() {
        final Cluster cluster = new Cluster(0, new Centroid(new double[] {1.0, 2.0}));
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                cluster.recalculateFromSums(new double[] {Double.NaN, 1.0}, 0);
            }
        }, "Cluster.recalculateFromSums rejects NaN sum even when count is zero");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                cluster.recalculateFromSums(new double[] {Double.POSITIVE_INFINITY, 1.0}, 2);
            }
        }, "Cluster.recalculateFromSums rejects infinite sum");

        final Point[] overflowData = points(new double[][] {{1e308, 0.0}, {1e308, 0.0}});
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                model(1, 5, 1e-6).fit(overflowData);
            }
        }, "sum overflow to Infinity during centroid update is rejected cleanly");

        final Centroid[] oneCentroid = centroids(new double[][] {{0.0, 0.0}});
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                new KMeansResult(new Centroid[0], new int[] {0}, 1, true, 0.0, 0);
            }
        }, "KMeansResult rejects empty centroid array");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                new KMeansResult(oneCentroid, new int[0], 1, true, 0.0, 0);
            }
        }, "KMeansResult rejects empty assignments array");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                new KMeansResult(oneCentroid, new int[] {1}, 1, true, 0.0, 0);
            }
        }, "KMeansResult rejects out-of-range cluster assignment");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                new KMeansResult(oneCentroid, new int[] {0}, 1, true, -1.0, 0);
            }
        }, "KMeansResult rejects negative SSE");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                new KMeansResult(oneCentroid, new int[] {0}, -1, true, 0.0, 0);
            }
        }, "KMeansResult rejects negative iteration count");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                new KMeansResult(oneCentroid, new int[] {0}, 1, true, 0.0, -1);
            }
        }, "KMeansResult rejects negative emptyClusterUpdates");
    }

    private static void testDatasetLoaderExpanded() {
        File whitespace = null;
        File semicolon = null;
        File commentsAndBlanks = null;
        File headerAndData = null;
        File headerOnly = null;
        File emptyFile = null;
        File badFirstNaN = null;
        File badFirstQuestion = null;
        File badFirstEmptyField = null;
        File badFirstMixed = null;
        File badFirstInfinity = null;
        File badLaterAlpha = null;
        File badLaterQuestion = null;
        File badLaterEmptyField = null;
        File badLaterNaN = null;
        File badLaterInfinity = null;
        File badDimensions = null;

        try {
            whitespace = File.createTempFile("kmeans-ws", ".txt");
            write(whitespace, "1.0   2.5\n3.0\t4.5\n");
            Point[] wsPoints = new DatasetLoader().load(whitespace.getAbsolutePath());
            check(wsPoints.length == 2
                            && wsPoints[0].getCoordinate(0) == 1.0
                            && wsPoints[1].getCoordinate(1) == 4.5,
                    "dataset loader reads whitespace-separated rows via String path");

            semicolon = File.createTempFile("kmeans-semi", ".csv");
            write(semicolon, "1;2;3\n4;5;6\n");
            Point[] semiPoints = new DatasetLoader().load(semicolon);
            check(semiPoints.length == 2
                            && semiPoints[0].getDimensions() == 3
                            && semiPoints[1].getCoordinate(2) == 6.0,
                    "dataset loader reads semicolon-separated 3D rows");

            commentsAndBlanks = File.createTempFile("kmeans-comments", ".csv");
            write(commentsAndBlanks, "\n# leading comment\n\n1,2\n  # mid comment\n\n3,4\n\n");
            Point[] commentPoints = new DatasetLoader().load(commentsAndBlanks);
            check(commentPoints.length == 2
                            && commentPoints[0].getCoordinate(0) == 1.0
                            && commentPoints[1].getCoordinate(1) == 4.0,
                    "dataset loader skips blank lines and # comment lines");

            headerAndData = File.createTempFile("kmeans-valid-header", ".csv");
            write(headerAndData, "# comment before header\ncol_a,col_b\n5,6\n7,8\n");
            Point[] headerPoints = new DatasetLoader().load(headerAndData);
            check(headerPoints.length == 2
                            && headerPoints[0].getCoordinate(0) == 5.0
                            && headerPoints[1].getCoordinate(1) == 8.0,
                    "dataset loader skips valid text header after comments and parses data");

            headerOnly = File.createTempFile("kmeans-header-only", ".csv");
            write(headerOnly, "x,y\n");
            expectLoaderError(headerOnly, "at least one point",
                    "dataset loader rejects header-only file");

            emptyFile = File.createTempFile("kmeans-empty", ".csv");
            write(emptyFile, "\n# only comment\n\n");
            expectLoaderError(emptyFile, "at least one point",
                    "dataset loader rejects empty or comment-only file");

            badFirstNaN = File.createTempFile("kmeans-first-nan", ".csv");
            write(badFirstNaN, "1,NaN\n2,3\n");
            expectLoaderError(badFirstNaN, "line 1",
                    "dataset loader rejects malformed first row 1,NaN");

            badFirstQuestion = File.createTempFile("kmeans-first-q", ".csv");
            write(badFirstQuestion, "1,?\n2,3\n");
            expectLoaderError(badFirstQuestion, "line 1",
                    "dataset loader rejects malformed first row 1,?");

            badFirstEmptyField = File.createTempFile("kmeans-first-empty", ".csv");
            write(badFirstEmptyField, "1,,3\n4,5,6\n");
            expectLoaderError(badFirstEmptyField, "line 1",
                    "dataset loader rejects malformed first row 1,,3");

            badFirstMixed = File.createTempFile("kmeans-first-mixed", ".csv");
            write(badFirstMixed, "1,abc\n2,3\n");
            expectLoaderError(badFirstMixed, "line 1",
                    "dataset loader rejects mixed numeric/text first row 1,abc");

            badFirstInfinity = File.createTempFile("kmeans-first-inf", ".csv");
            write(badFirstInfinity, "Infinity,2\n3,4\n");
            expectLoaderError(badFirstInfinity, "line 1",
                    "dataset loader rejects non-finite first row Infinity,2");

            badLaterAlpha = File.createTempFile("kmeans-later-alpha", ".csv");
            write(badLaterAlpha, "1,2\n3,abc\n");
            expectLoaderError(badLaterAlpha, "line 2",
                    "dataset loader rejects non-numeric token abc on later row");

            badLaterQuestion = File.createTempFile("kmeans-later-q", ".csv");
            write(badLaterQuestion, "1,2\n3,?\n");
            expectLoaderError(badLaterQuestion, "line 2",
                    "dataset loader rejects missing-value token ? on later row");

            badLaterEmptyField = File.createTempFile("kmeans-later-empty", ".csv");
            write(badLaterEmptyField, "1,2,3\n1,,2\n");
            expectLoaderError(badLaterEmptyField, "line 2",
                    "dataset loader rejects empty field 1,,2 on later row");

            badLaterNaN = File.createTempFile("kmeans-later-nan", ".csv");
            write(badLaterNaN, "1,2\n3,NaN\n");
            expectLoaderError(badLaterNaN, "line 2",
                    "dataset loader rejects NaN on later row");

            badLaterInfinity = File.createTempFile("kmeans-later-inf", ".csv");
            write(badLaterInfinity, "1,2\n-Infinity,4\n");
            expectLoaderError(badLaterInfinity, "line 2",
                    "dataset loader rejects Infinity on later row");

            badDimensions = File.createTempFile("kmeans-dims", ".csv");
            write(badDimensions, "1,2,3\n4,5\n");
            expectLoaderError(badDimensions, "dimension",
                    "dataset loader rejects inconsistent row dimensions");

            expect(NullPointerException.class, new Runnable() {
                public void run() {
                    try {
                        new DatasetLoader().load((String) null);
                    } catch (IOException ex) {
                        throw new RuntimeException(ex);
                    }
                }
            }, "dataset loader rejects null String path");

            expect(NullPointerException.class, new Runnable() {
                public void run() {
                    try {
                        new DatasetLoader().load((File) null);
                    } catch (IOException ex) {
                        throw new RuntimeException(ex);
                    }
                }
            }, "dataset loader rejects null File");
        } catch (IOException ex) {
            check(false, "expanded dataset loader tests could not be prepared: " + ex.getMessage());
        } finally {
            deleteQuietly(whitespace);
            deleteQuietly(semicolon);
            deleteQuietly(commentsAndBlanks);
            deleteQuietly(headerAndData);
            deleteQuietly(headerOnly);
            deleteQuietly(emptyFile);
            deleteQuietly(badFirstNaN);
            deleteQuietly(badFirstQuestion);
            deleteQuietly(badFirstEmptyField);
            deleteQuietly(badFirstMixed);
            deleteQuietly(badFirstInfinity);
            deleteQuietly(badLaterAlpha);
            deleteQuietly(badLaterQuestion);
            deleteQuietly(badLaterEmptyField);
            deleteQuietly(badLaterNaN);
            deleteQuietly(badLaterInfinity);
            deleteQuietly(badDimensions);
        }
    }

    private static void testConfigConstructorAndResultDimensionValidation() {
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                new KMeansConfig(2, 10, Double.POSITIVE_INFINITY, 1L);
            }
        }, "KMeansConfig rejects positive infinity tolerance");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                new KMeansConfig(2, 10, Double.NEGATIVE_INFINITY, 1L);
            }
        }, "KMeansConfig rejects negative infinity tolerance");
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                new KMeansConfig(2, 10, 1e-6, 1L, -1);
            }
        }, "KMeansConfig rejects negative parallel threshold");
        expect(NullPointerException.class, new Runnable() {
            public void run() {
                new SequentialKMeans(null);
            }
        }, "SequentialKMeans rejects null config");
        expect(NullPointerException.class, new Runnable() {
            public void run() {
                new ParallelKMeans(null);
            }
        }, "ParallelKMeans rejects null config");
        expect(NullPointerException.class, new Runnable() {
            public void run() {
                new ParallelKMeans(new KMeansConfig(2, 10, 1e-6, 1L), null);
            }
        }, "ParallelKMeans rejects null caller-supplied ForkJoinPool");

        final Centroid[] mismatched = {
                new Centroid(new double[] {0.0, 0.0}),
                new Centroid(new double[] {1.0, 2.0, 3.0})
        };
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                new KMeansResult(mismatched, new int[] {0, 1}, 1, true, 0.0, 0);
            }
        }, "KMeansResult rejects centroids with inconsistent dimensions");
    }

    private static void testKMeansPlusPlusInitialization() {
        KMeansConfig fourArg = new KMeansConfig(3, 20, 1e-9, 42L);
        KMeansConfig fiveArg = new KMeansConfig(3, 20, 1e-9, 42L, 500);
        check(fourArg.getInitMethod() == KMeansConfig.InitMethod.RANDOM
                        && fiveArg.getInitMethod() == KMeansConfig.InitMethod.RANDOM,
                "existing KMeansConfig constructors default to InitMethod.RANDOM");

        expect(NullPointerException.class, new Runnable() {
            public void run() {
                new KMeansConfig(2, 10, 1e-6, 1L, 100, null);
            }
        }, "KMeansConfig rejects null InitMethod");

        double[][] separated = {
                {0, 0}, {0, 1}, {1, 0}, {1, 1},
                {50, 0}, {50, 1}, {51, 0}, {51, 1},
                {100, 100}, {100, 101}, {101, 100}, {101, 101}
        };
        Point[] sepPoints = points(separated);
        KMeansConfig kppConfig1 = new KMeansConfig(
                3, 30, 1e-9, 7L, 1000, KMeansConfig.InitMethod.KMEANS_PLUS_PLUS);
        KMeansConfig kppConfig2 = new KMeansConfig(
                3, 30, 1e-9, 7L, 1000, KMeansConfig.InitMethod.KMEANS_PLUS_PLUS);

        Centroid[] init1 = new SequentialKMeans(kppConfig1).initialCentroids(sepPoints);
        Centroid[] init2 = new SequentialKMeans(kppConfig2).initialCentroids(sepPoints);
        check(sameCentroids(init1, init2),
                "K-Means++ initialCentroids is deterministic for the same seed");
        check(distinctRows(coordinatesOf(init1)),
                "K-Means++ selects distinct initial rows");

        KMeansResult kppResult = new SequentialKMeans(kppConfig1).fit(sepPoints);
        check(kppResult.isConverged() && Math.abs(kppResult.getSse() - 6.0) < 1e-9,
                "K-Means++ reaches optimal SSE=6.0 on 3 separated clusters, got "
                        + kppResult.getSse());

        // K = 1 with K-Means++
        KMeansResult k1Result = new SequentialKMeans(
                new KMeansConfig(1, 20, 1e-9, 3L, 100, KMeansConfig.InitMethod.KMEANS_PLUS_PLUS))
                .fit(points(new double[][] {{0, 0}, {3, 0}, {0, 3}}));
        check(k1Result.isConverged() && samePoint(k1Result.getCentroids()[0], 1.0, 1.0),
                "K-Means++ handles K=1 cleanly");

        // K = N with K-Means++ selects every point distinctly with SSE = 0
        Point[] nEqualsK = points(new double[][] {{0, 0}, {10, 0}, {0, 10}, {10, 10}});
        KMeansResult knResult = new SequentialKMeans(
                new KMeansConfig(4, 20, 1e-9, 5L, 100, KMeansConfig.InitMethod.KMEANS_PLUS_PLUS))
                .fit(nEqualsK);
        check(knResult.isConverged()
                        && Math.abs(knResult.getSse()) < 1e-12
                        && distinctRows(coordinatesOf(knResult.getCentroids())),
                "K-Means++ handles K=N by selecting all distinct points with SSE=0");

        // Duplicate and all-identical points (zero total distance fallback)
        Point[] identical = points(new double[][] {{4, 4}, {4, 4}, {4, 4}, {4, 4}, {4, 4}});
        KMeansResult identicalResult = new SequentialKMeans(
                new KMeansConfig(3, 10, 1e-9, 11L, 100, KMeansConfig.InitMethod.KMEANS_PLUS_PLUS))
                .fit(identical);
        check(finiteResult(identicalResult)
                        && Math.abs(identicalResult.getSse()) < 1e-12
                        && identicalResult.getEmptyClusterUpdates() >= 1,
                "K-Means++ handles all-identical points without NaN or division by zero");

        Point[] duplicates = points(new double[][] {{1, 1}, {1, 1}, {9, 9}, {9, 9}});
        KMeansResult dupResult = new SequentialKMeans(
                new KMeansConfig(3, 10, 1e-9, 11L, 100, KMeansConfig.InitMethod.KMEANS_PLUS_PLUS))
                .fit(duplicates);
        check(finiteResult(dupResult) && Math.abs(dupResult.getSse()) < 1e-12,
                "K-Means++ handles duplicate points cleanly when K > unique coordinates");
    }

    private static void expectLoaderError(File file, String expectedSubstring, String message)
            throws IOException {
        try {
            new DatasetLoader().load(file);
            check(false, message + " (no exception)");
        } catch (IllegalArgumentException ex) {
            check(ex.getMessage() != null && ex.getMessage().indexOf(expectedSubstring) >= 0,
                    message + " (got: " + ex.getMessage() + ")");
        }
    }

    private static void deleteQuietly(File file) {
        if (file != null && file.exists()) {
            file.delete();
        }
    }

    private static void write(File file, String contents) throws IOException {
        PrintWriter writer = new PrintWriter(
                new OutputStreamWriter(new FileOutputStream(file), StandardCharsets.UTF_8));
        try {
            writer.print(contents);
        } finally {
            writer.close();
        }
    }
}
