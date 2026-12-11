package kmeans;

import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.io.PrintStream;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.util.HashSet;
import java.util.Set;
import javax.imageio.ImageIO;

/**
 * Automated self-checks for {@link ClusterVisualizer} and CLI {@code --plot}.
 */
public final class ClusterVisualizerSelfCheck {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        testValid2DPngExport();
        testKEqualsOne();
        testEmptyCluster();
        testIdenticalCoordinates();
        testHigherDimensionalProjection();
        testLargeDataset();
        testManyClustersBeyondPalette();
        testInvalidArguments();
        testCliPlotIntegration();

        System.out.println();
        System.out.println("==============================");
        System.out.println("PASSED: " + passed);
        System.out.println("FAILED: " + failed);
        System.out.println("==============================");

        if (failed > 0) {
            System.out.println("VISUALIZER CHECKS FAILED");
            System.exit(1);
        }
        System.out.println("ALL VISUALIZER CHECKS PASSED");
    }

    private static void testValid2DPngExport() {
        Point[] data = points(new double[][] {
            {0, 0}, {0, 2}, {2, 0}, {2, 2},
            {10, 10}, {10, 12}, {12, 10}, {12, 12}
        });
        KMeansResult result = new SequentialKMeans(
                new KMeansConfig(2, 30, 1e-9, 1L)).fit(data);

        File png = null;
        try {
            png = File.createTempFile("kmeans-vis-2d", ".png");
            ClusterVisualizer.savePng(data, result, "2D Two Clusters", png);

            check(png.exists() && png.length() > 0,
                    "2D scatter plot PNG file exists and is non-empty");
            BufferedImage decoded = ImageIO.read(png);
            check(decoded != null && decoded.getWidth() == 1100 && decoded.getHeight() == 720,
                    "2D PNG decodes via ImageIO with expected dimensions 1100x720");
            check(countDistinctRgb(decoded) > 5,
                    "2D PNG contains multiple distinct rendered colors");
        } catch (IOException ex) {
            check(false, "2D PNG export failed: " + ex.getMessage());
        } finally {
            deleteQuietly(png);
        }
    }

    private static void testKEqualsOne() {
        Point[] data = points(new double[][] {{1, 1}, {2, 3}, {4, 2}});
        KMeansResult result = new SequentialKMeans(
                new KMeansConfig(1, 20, 1e-9, 1L)).fit(data);
        BufferedImage image = ClusterVisualizer.render(data, result, "K=1 Plot");
        check(image != null && image.getWidth() == 1100 && image.getHeight() == 720,
                "K=1 cluster plot renders cleanly");
    }

    private static void testEmptyCluster() {
        Point[] data = points(new double[][] {
            {0, 0}, {0, 2}, {10, 0}, {10, 2}
        });
        Centroid[] initial = {
            new Centroid(new double[] {0, 1}),
            new Centroid(new double[] {5, 5}),
            new Centroid(new double[] {10, 1})
        };
        KMeansResult result = new ParallelKMeans(
                new KMeansConfig(3, 10, 1e-9, 1L, 1)).fit(data, initial);

        File png = null;
        try {
            png = File.createTempFile("kmeans-vis-empty", ".png");
            ClusterVisualizer.savePng(data, result, png);
            BufferedImage decoded = ImageIO.read(png);
            check(result.getEmptyClusterUpdates() > 0 && decoded != null,
                    "Empty-cluster plot renders and decodes cleanly");
        } catch (IOException ex) {
            check(false, "Empty-cluster PNG export failed: " + ex.getMessage());
        } finally {
            deleteQuietly(png);
        }
    }

    private static void testIdenticalCoordinates() {
        Point[] data = points(new double[][] {
            {5, 5}, {5, 5}, {5, 5}, {5, 5}
        });
        KMeansResult result = new SequentialKMeans(
                new KMeansConfig(2, 10, 1e-9, 1L)).fit(data);
        BufferedImage image = ClusterVisualizer.render(data, result, "Identical Points");
        check(image != null && countDistinctRgb(image) > 2,
                "Identical coordinates (zero span) render cleanly without division by zero");
    }

    private static void testHigherDimensionalProjection() {
        Point[] data = points(new double[][] {
            {0, 0, 10, 20}, {1, 1, 11, 21},
            {20, 20, 30, 40}, {21, 21, 31, 41}
        });
        KMeansResult result = new SequentialKMeans(
                new KMeansConfig(2, 20, 1e-9, 2L)).fit(data);

        File png = null;
        try {
            png = File.createTempFile("kmeans-vis-4d", ".png");
            ClusterVisualizer.savePng(data, result, "4D Projection", png);
            BufferedImage decoded = ImageIO.read(png);
            check(decoded != null,
                    "4D dataset projects dimensions 0 and 1 cleanly to PNG");
        } catch (IOException ex) {
            check(false, "4D projection PNG export failed: " + ex.getMessage());
        } finally {
            deleteQuietly(png);
        }
    }

    private static void testLargeDataset() {
        double[][] raw = new double[15_000][2];
        for (int i = 0; i < raw.length; i++) {
            int g = i % 3;
            raw[i][0] = g * 50.0 + (i % 19);
            raw[i][1] = g * 50.0 + ((i / 3) % 17);
        }
        Point[] data = points(raw);
        KMeansResult result = new ParallelKMeans(
                new KMeansConfig(3, 20, 1e-6, 5L, 500)).fit(data);

        File png = null;
        try {
            png = File.createTempFile("kmeans-vis-large", ".png");
            ClusterVisualizer.savePng(data, result, "Large Dataset", png);
            BufferedImage decoded = ImageIO.read(png);
            check(decoded != null && png.length() > 1000,
                    "Large 15,000-point dataset renders cleanly to PNG");
        } catch (IOException ex) {
            check(false, "Large dataset PNG export failed: " + ex.getMessage());
        } finally {
            deleteQuietly(png);
        }
    }

    private static void testManyClustersBeyondPalette() {
        double[][] raw = new double[28][2];
        for (int i = 0; i < raw.length; i++) {
            raw[i][0] = i * 5.0;
            raw[i][1] = (i % 7) * 4.0;
        }
        Point[] data = points(raw);
        KMeansResult result = new SequentialKMeans(
                new KMeansConfig(14, 20, 1e-9, 3L)).fit(data);
        BufferedImage image = ClusterVisualizer.render(data, result, "K=14");
        check(image != null && countDistinctRgb(image) > 10,
                "K=14 exceeding 10-color palette renders cleanly with generated colors");
    }

    private static void testInvalidArguments() {
        final Point[] valid2D = points(new double[][] {{0, 0}, {1, 1}});
        final KMeansResult validResult = new SequentialKMeans(
                new KMeansConfig(1, 5, 1e-9, 1L)).fit(valid2D);

        expect(NullPointerException.class, new Runnable() {
            public void run() {
                ClusterVisualizer.render(null, validResult);
            }
        }, "rejects null dataset");

        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                ClusterVisualizer.render(new Point[0], validResult);
            }
        }, "rejects empty dataset");

        expect(NullPointerException.class, new Runnable() {
            public void run() {
                ClusterVisualizer.render(valid2D, null);
            }
        }, "rejects null result");

        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                ClusterVisualizer.render(points(new double[][] {{0, 0}, {1, 1}, {2, 2}}), validResult);
            }
        }, "rejects mismatched dataset and assignment lengths");

        final Point[] oneDim = points(new double[][] {{0}, {1}});
        final KMeansResult oneDimResult = new SequentialKMeans(
                new KMeansConfig(1, 5, 1e-9, 1L)).fit(oneDim);
        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                ClusterVisualizer.render(oneDim, oneDimResult);
            }
        }, "rejects 1D dataset");

        expect(NullPointerException.class, new Runnable() {
            public void run() {
                try {
                    ClusterVisualizer.savePng(valid2D, validResult, (File) null);
                } catch (IOException ex) {
                    throw new RuntimeException(ex);
                }
            }
        }, "rejects null output File");

        expect(IllegalArgumentException.class, new Runnable() {
            public void run() {
                try {
                    ClusterVisualizer.savePng(valid2D, validResult, "title", "   ");
                } catch (IOException ex) {
                    throw new RuntimeException(ex);
                }
            }
        }, "rejects blank output path");
    }

    private static void testCliPlotIntegration() {
        File csv = null;
        File png = null;
        try {
            csv = File.createTempFile("kmeans-cli-vis", ".csv");
            writeText(csv, "x,y\n0,0\n0,2\n2,0\n2,2\n10,10\n10,12\n12,10\n12,12\n");
            png = new File(csv.getParentFile(), "kmeans-cli-plot-" + System.nanoTime() + ".png");

            ByteArrayOutputStream outWithout = new ByteArrayOutputStream();
            ByteArrayOutputStream errWithout = new ByteArrayOutputStream();
            int exitWithout = KMeansExperiment.execute(
                    new String[] {"--data", csv.getAbsolutePath(), "--k", "2", "--seed", "1"},
                    new PrintStream(outWithout, true, StandardCharsets.UTF_8),
                    new PrintStream(errWithout, true, StandardCharsets.UTF_8));
            String stdoutWithout = outWithout.toString(StandardCharsets.UTF_8);
            check(exitWithout == 0 && !stdoutWithout.contains("Plot saved"),
                    "omitting --plot preserves existing CLI output without saving a plot");

            ByteArrayOutputStream outWith = new ByteArrayOutputStream();
            ByteArrayOutputStream errWith = new ByteArrayOutputStream();
            int exitWith = KMeansExperiment.execute(
                    new String[] {
                        "--data", csv.getAbsolutePath(),
                        "--mode", "parallel",
                        "--k", "2",
                        "--seed", "1",
                        "--plot", png.getAbsolutePath()
                    },
                    new PrintStream(outWith, true, StandardCharsets.UTF_8),
                    new PrintStream(errWith, true, StandardCharsets.UTF_8));
            String stdoutWith = outWith.toString(StandardCharsets.UTF_8);

            BufferedImage decoded = ImageIO.read(png);
            check(exitWith == 0
                            && stdoutWith.contains("Plot saved        : " + png.getAbsolutePath())
                            && png.exists()
                            && decoded != null,
                    "CLI --plot generates a readable PNG file and reports its path");

            ByteArrayOutputStream outBad = new ByteArrayOutputStream();
            ByteArrayOutputStream errBad = new ByteArrayOutputStream();
            int exitBad = KMeansExperiment.execute(
                    new String[] {"--data", csv.getAbsolutePath(), "--plot"},
                    new PrintStream(outBad, true, StandardCharsets.UTF_8),
                    new PrintStream(errBad, true, StandardCharsets.UTF_8));
            check(exitBad != 0 && errBad.toString(StandardCharsets.UTF_8).contains("missing value"),
                    "CLI rejects --plot without a path argument");
        } catch (IOException ex) {
            check(false, "CLI --plot integration test failed: " + ex.getMessage());
        } finally {
            deleteQuietly(csv);
            deleteQuietly(png);
        }
    }

    private static int countDistinctRgb(BufferedImage image) {
        Set<Integer> colors = new HashSet<Integer>();
        for (int y = 0; y < image.getHeight(); y += 4) {
            for (int x = 0; x < image.getWidth(); x += 4) {
                colors.add(image.getRGB(x, y));
            }
        }
        return colors.size();
    }

    private static Point[] points(double[][] raw) {
        Point[] result = new Point[raw.length];
        for (int i = 0; i < raw.length; i++) {
            result[i] = new Point(raw[i]);
        }
        return result;
    }

    private static void writeText(File file, String content) throws IOException {
        PrintWriter writer = new PrintWriter(
                new OutputStreamWriter(new FileOutputStream(file), StandardCharsets.UTF_8));
        try {
            writer.print(content);
        } finally {
            writer.close();
        }
    }

    private static void deleteQuietly(File file) {
        if (file != null && file.exists()) {
            file.delete();
        }
    }

    private static void expect(Class<?> expected, Runnable action, String message) {
        try {
            action.run();
            check(false, message + " (no exception)");
        } catch (RuntimeException ex) {
            check(expected.isInstance(ex), message + " (got " + ex.getClass().getSimpleName() + ")");
        }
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
