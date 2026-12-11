package kmeans;

import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.concurrent.ForkJoinPool;

/**
 * Benchmarks {@link SequentialKMeans} vs {@link ParallelKMeans} across dataset
 * sizes, dimensions, cluster counts, and Fork/Join thresholds, and writes clean
 * CSV results to {@code benchmark_results.csv}.
 *
 * <p><b>Seed strategy.</b> Dataset generation uses {@code 42L + size * 31L + dimensions}
 * so each {@code (N, D)} workload is deterministic and reproducible. K-Means
 * initialization uses {@code KMeansConfig} seed {@code 42L}, and both algorithms
 * receive identical {@code Point[]} data and {@code Centroid[]} initial centers.
 */
public final class KMeansBenchmark {

    private static final String CSV_OUTPUT_PATH = "benchmark_results.csv";
    private static final String CSV_HEADER =
            "N,K,Dimensions,Threshold,SequentialMedian(ms),ParallelMedian(ms),Speedup,ParallelFaster,SSE";

    private static final int[] SIZES = {
        10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000
    };
    private static final int[] DIMENSIONS = {2, 8, 16};
    private static final int[] K_VALUES = {2, 4};
    private static final int[] THRESHOLDS = {
        100, 250, 500, 1000, 2000, 5000, 10000
    };
    private static final int WARMUP_ROUNDS = 5;
    private static final int REPEATS = 10;

    public static void main(String[] args) {

        long benchmarkStartNanos = System.nanoTime();
        List<String> csvRows = new ArrayList<String>();
        System.out.println(CSV_HEADER);

        ForkJoinPool sharedPool = new ForkJoinPool();
        try {
            for (int size : SIZES) {
                for (int dimensions : DIMENSIONS) {

                    Point[] data = generateDataset(size, dimensions);

                    for (int k : K_VALUES) {

                        KMeansConfig seqConfig = new KMeansConfig(
                            k, 100, 1e-6, 42L, THRESHOLDS[0]
                        );
                        SequentialKMeans sequential =
                            new SequentialKMeans(seqConfig);
                        Centroid[] initial =
                            sequential.initialCentroids(data);

                        // Warm-up sequential baseline (excluded from timing)
                        for (int w = 0; w < WARMUP_ROUNDS; w++) {
                            sequential.fit(data, initial);
                        }

                        long[] sequentialTimes = new long[REPEATS];
                        KMeansResult seqResult = null;
                        for (int r = 0; r < REPEATS; r++) {
                            long start = System.nanoTime();
                            seqResult = sequential.fit(data, initial);
                            sequentialTimes[r] = System.nanoTime() - start;
                        }

                        double seqMedianMs = medianNanos(sequentialTimes) / 1_000_000.0;
                        double seqSse = seqResult.getSse();

                        int bestThreshold = THRESHOLDS[0];
                        double bestSpeedup = Double.NEGATIVE_INFINITY;
                        double bestParMedianMs = 0.0;

                        for (int threshold : THRESHOLDS) {

                            KMeansConfig parConfig = new KMeansConfig(
                                k, 100, 1e-6, 42L, threshold
                            );
                            ParallelKMeans parallel =
                                new ParallelKMeans(parConfig, sharedPool);

                            // Warm-up parallel (excluded from timing)
                            for (int w = 0; w < WARMUP_ROUNDS; w++) {
                                parallel.fit(data, initial);
                            }

                            long[] parallelTimes = new long[REPEATS];
                            for (int r = 0; r < REPEATS; r++) {
                                long start = System.nanoTime();
                                KMeansResult parResult = parallel.fit(data, initial);
                                parallelTimes[r] = System.nanoTime() - start;

                                if (!sameAssignments(
                                    seqResult.getAssignments(),
                                    parResult.getAssignments())) {

                                    throw new IllegalStateException(
                                        "Sequential and Parallel assignments differ! N="
                                            + size + " D=" + dimensions + " K=" + k
                                            + " threshold=" + threshold
                                    );
                                }

                                double parSse = parResult.getSse();
                                double sseDiff = Math.abs(seqSse - parSse);
                                double sseTolerance = Math.max(
                                    1e-8,
                                    1e-10 * Math.max(Math.abs(seqSse), Math.abs(parSse))
                                );
                                if (sseDiff > sseTolerance) {

                                    throw new IllegalStateException(
                                        "SSE results differ! diff=" + sseDiff
                                            + " tolerance=" + sseTolerance
                                    );
                                }
                            }

                            double parMedianMs = medianNanos(parallelTimes) / 1_000_000.0;
                            double speedup = seqMedianMs / parMedianMs;
                            boolean parallelFaster = parMedianMs < seqMedianMs;

                            if (speedup > bestSpeedup) {
                                bestSpeedup = speedup;
                                bestThreshold = threshold;
                                bestParMedianMs = parMedianMs;
                            }

                            String row = String.format(
                                Locale.US,
                                "%d,%d,%d,%d,%.3f,%.3f,%.3f,%s,%.6f",
                                size, k, dimensions, threshold,
                                seqMedianMs, parMedianMs, speedup,
                                parallelFaster, seqSse
                            );
                            csvRows.add(row);
                            System.out.println(row);
                        }

                        System.out.printf(
                            Locale.US,
                            "# BEST N=%d K=%d D=%d -> threshold=%d seqMedian=%.3fms parMedian=%.3fms speedup=%.3fx parallelFaster=%s%n",
                            size, k, dimensions, bestThreshold,
                            seqMedianMs, bestParMedianMs, bestSpeedup,
                            bestParMedianMs < seqMedianMs
                        );
                    }
                }
            }
        } finally {
            sharedPool.shutdown();
        }

        try {
            writeCsv(CSV_OUTPUT_PATH, csvRows);
        } catch (IOException ex) {
            System.err.println("Failed to write " + CSV_OUTPUT_PATH + ": " + ex.getMessage());
            System.exit(1);
        }

        double totalSeconds = (System.nanoTime() - benchmarkStartNanos) / 1_000_000_000.0;
        System.out.printf(
            Locale.US,
            "# Benchmark completed in %.2f s (%d rows written to %s)%n",
            totalSeconds, csvRows.size(), CSV_OUTPUT_PATH
        );
    }

    private static void writeCsv(String path, List<String> rows) throws IOException {
        PrintWriter writer = new PrintWriter(
            new OutputStreamWriter(new FileOutputStream(path), StandardCharsets.UTF_8)
        );
        try {
            writer.println(CSV_HEADER);
            for (String row : rows) {
                writer.println(row);
            }
        } finally {
            writer.close();
        }
    }

    private static double medianNanos(long[] samples) {
        long[] sorted = samples.clone();
        Arrays.sort(sorted);
        int mid = sorted.length / 2;
        if (sorted.length % 2 == 0) {
            return (sorted[mid - 1] + sorted[mid]) / 2.0;
        }
        return sorted[mid];
    }

    private static Point[] generateDataset(int size, int dimensions) {

        double[][] centers = new double[4][dimensions];
        for (int c = 0; c < 4; c++) {
            for (int d = 0; d < dimensions; d++) {
                centers[c][d] = ((c >> (d % 2)) & 1) * 100.0;
            }
        }

        Random random = new Random(42L + size * 31L + dimensions);
        Point[] data = new Point[size];

        for (int i = 0; i < size; i++) {
            double[] center = centers[i % centers.length];
            double[] coords = new double[dimensions];
            for (int d = 0; d < dimensions; d++) {
                coords[d] = center[d] + random.nextGaussian() * 8.0;
            }
            data[i] = new Point(coords);
        }

        return data;
    }

    private static boolean sameAssignments(
        int[] first, int[] second) {

        if (first.length != second.length) {
            return false;
        }

        for (int i = 0; i < first.length; i++) {
            if (first[i] != second[i]) {
                return false;
            }
        }

        return true;
    }
}
