
package kmeans;

import java.util.Random;

public final class KMeansBenchmark {

    private static final int[] DATASET_SIZES = {1000, 5000, 10000};
    private static final int[] K_VALUES = {2, 4};
    private static final int REPEATS = 3;

    public static void main(String[] args) {

        System.out.println(
            "N,K,Sequential_ms,Parallel_ms,Speedup,Sequential_ms_per_iteration,Parallel_ms_per_iteration,SSE"
        );

        for (int size : DATASET_SIZES) {

            Point[] data = generateDataset(size);

            for (int k : K_VALUES) {

                KMeansConfig config = new KMeansConfig(
                    k, 100, 1e-6, 42L, 500
                );

                SequentialKMeans sequential =
                    new SequentialKMeans(config);

                ParallelKMeans parallel =
                    new ParallelKMeans(config);

                Centroid[] initial =
                    sequential.initialCentroids(data);

                // Warm up both algorithms
                sequential.fit(data, initial);
                parallel.fit(data, initial);

                long seqTime = 0;
                long parTime = 0;

                KMeansResult seqResult = null;
                KMeansResult parResult = null;

                for (int r = 0; r < REPEATS; r++) {

                    long start = System.nanoTime();
                    seqResult = sequential.fit(data, initial);
                    seqTime += System.nanoTime() - start;

                    start = System.nanoTime();
                    parResult = parallel.fit(data, initial);
                    parTime += System.nanoTime() - start;
                }

                if (!sameAssignments(
                    seqResult.getAssignments(),
                    parResult.getAssignments())) {
                    throw new IllegalStateException(
                        "Assignments do not match"
                    );
                }

                if (Math.abs(
                    seqResult.getSse() - parResult.getSse()
                ) > 1e-8) {
                    throw new IllegalStateException(
                        "SSE values do not match"
                    );
                }

                double seqMs =
                    seqTime / 1_000_000.0 / REPEATS;

                double parMs =
                    parTime / 1_000_000.0 / REPEATS;

                double speedup = seqMs / parMs;

                System.out.printf(
                    java.util.Locale.US,
                    "%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.6f%n",
                    size, k,
                    seqMs, parMs, speedup,
                    seqMs / seqResult.getIterations(),
                    parMs / parResult.getIterations(),
                    seqResult.getSse()
                );
            }
        }
    }

    private static Point[] generateDataset(int size) {

        double[][] centers = {
            {0, 0}, {100, 100},
            {0, 100}, {100, 0}
        };

        Random random = new Random(42L + size);
        Point[] data = new Point[size];

        for (int i = 0; i < size; i++) {

            double[] center = centers[i % centers.length];

            double x = center[0] +
                random.nextGaussian() * 8;

            double y = center[1] +
                random.nextGaussian() * 8;

            data[i] = new Point(new double[]{x, y});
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

