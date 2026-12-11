package kmeans;

import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Font;
import java.awt.FontMetrics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.util.Locale;
import javax.imageio.ImageIO;

/**
 * Headless 2D scatter plot visualizer for K-Means clustering results.
 *
 * <p>Renders data points colored by cluster assignment together with clearly
 * marked centroids, axes, gridlines, run metrics, and a cluster legend to a
 * {@link BufferedImage} and exports it as a PNG file via {@link ImageIO}.
 * For datasets with more than two dimensions, dimensions 0 and 1 are projected
 * and explicitly labeled.
 */
public final class ClusterVisualizer {

    private static final int IMAGE_WIDTH = 1100;
    private static final int IMAGE_HEIGHT = 720;

    private static final int PLOT_LEFT = 95;
    private static final int PLOT_TOP = 95;
    private static final int PLOT_WIDTH = 685;
    private static final int PLOT_HEIGHT = 535;
    private static final int LEGEND_LEFT = 805;

    private static final Color[] PALETTE = {
        new Color(31, 119, 180),
        new Color(255, 127, 14),
        new Color(44, 160, 44),
        new Color(214, 39, 40),
        new Color(148, 103, 189),
        new Color(140, 86, 75),
        new Color(227, 119, 194),
        new Color(23, 190, 207),
        new Color(188, 189, 34),
        new Color(127, 127, 127)
    };

    private ClusterVisualizer() {
    }

    /** Renders a 2D cluster scatter plot using the default title. */
    public static BufferedImage render(Point[] data, KMeansResult result) {
        return render(data, result, "K-Means Cluster Visualization");
    }

    /**
     * Renders a 2D cluster scatter plot for {@code data} and {@code result}.
     * Datasets with more than two dimensions project dimension 0 (X) vs dimension 1 (Y).
     */
    public static BufferedImage render(Point[] data, KMeansResult result, String title) {
        int dimensions = validateInputs(data, result);
        String resolvedTitle = (title == null || title.trim().isEmpty())
                ? "K-Means Cluster Visualization"
                : title.trim();

        Centroid[] centroids = result.getCentroids();
        int[] assignments = result.getAssignments();
        int k = centroids.length;
        int[] clusterCounts = countAssignments(assignments, k);

        double[] bounds = computePlotBounds(data, centroids);
        double minX = bounds[0];
        double maxX = bounds[1];
        double minY = bounds[2];
        double maxY = bounds[3];

        BufferedImage image = new BufferedImage(
                IMAGE_WIDTH, IMAGE_HEIGHT, BufferedImage.TYPE_INT_ARGB);
        Graphics2D g = image.createGraphics();
        try {
            g.setRenderingHint(
                    RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            g.setRenderingHint(
                    RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);

            g.setColor(Color.WHITE);
            g.fillRect(0, 0, IMAGE_WIDTH, IMAGE_HEIGHT);

            drawHeader(g, resolvedTitle, data.length, dimensions, result);
            drawGridAndAxes(g, dimensions, minX, maxX, minY, maxY);
            drawPoints(g, data, assignments, k, minX, maxX, minY, maxY);
            drawCentroids(g, centroids, minX, maxX, minY, maxY);
            drawLegend(g, centroids, clusterCounts);
        } finally {
            g.dispose();
        }
        return image;
    }

    /** Renders and writes a PNG visualization to {@code outputPath}. */
    public static void savePng(
            Point[] data, KMeansResult result, String title, String outputPath) throws IOException {
        if (outputPath == null) {
            throw new NullPointerException("outputPath must not be null");
        }
        if (outputPath.trim().isEmpty()) {
            throw new IllegalArgumentException("outputPath must not be empty");
        }
        savePng(data, result, title, new File(outputPath));
    }

    /** Renders and writes a PNG visualization to {@code outputFile} using the default title. */
    public static void savePng(Point[] data, KMeansResult result, File outputFile)
            throws IOException {
        savePng(data, result, "K-Means Cluster Visualization", outputFile);
    }

    /** Renders and writes a PNG visualization to {@code outputFile}. */
    public static void savePng(
            Point[] data, KMeansResult result, String title, File outputFile) throws IOException {
        if (outputFile == null) {
            throw new NullPointerException("outputFile must not be null");
        }
        BufferedImage image = render(data, result, title);
        File parent = outputFile.getAbsoluteFile().getParentFile();
        if (parent != null && !parent.exists() && !parent.mkdirs()) {
            throw new IOException("failed to create output directory: " + parent);
        }
        if (!ImageIO.write(image, "png", outputFile)) {
            throw new IOException("no PNG writer available for " + outputFile);
        }
    }

    private static int validateInputs(Point[] data, KMeansResult result) {
        if (data == null) {
            throw new NullPointerException("dataset must not be null");
        }
        if (data.length == 0) {
            throw new IllegalArgumentException("dataset must contain at least one point");
        }
        if (result == null) {
            throw new NullPointerException("result must not be null");
        }
        int[] assignments = result.getAssignments();
        if (assignments.length != data.length) {
            throw new IllegalArgumentException(
                    "assignments length " + assignments.length
                            + " does not match dataset size " + data.length);
        }
        if (data[0] == null) {
            throw new NullPointerException("point 0 must not be null");
        }
        int dimensions = data[0].getDimensions();
        if (dimensions < 2) {
            throw new IllegalArgumentException(
                    "visualization requires at least 2 dimensions, got " + dimensions);
        }
        for (int i = 0; i < data.length; i++) {
            Point p = data[i];
            if (p == null) {
                throw new NullPointerException("point " + i + " must not be null");
            }
            if (p.getDimensions() != dimensions) {
                throw new IllegalArgumentException(
                        "point " + i + " has dimension " + p.getDimensions()
                                + " but expected " + dimensions);
            }
        }
        Centroid[] centroids = result.getCentroids();
        if (centroids[0].getDimensions() != dimensions) {
            throw new IllegalArgumentException(
                    "centroid dimension " + centroids[0].getDimensions()
                            + " does not match dataset dimension " + dimensions);
        }
        return dimensions;
    }

    private static double[] computePlotBounds(Point[] data, Centroid[] centroids) {
        double minX = Double.POSITIVE_INFINITY;
        double maxX = Double.NEGATIVE_INFINITY;
        double minY = Double.POSITIVE_INFINITY;
        double maxY = Double.NEGATIVE_INFINITY;

        for (Point p : data) {
            double x = p.getCoordinate(0);
            double y = p.getCoordinate(1);
            if (x < minX) {
                minX = x;
            }
            if (x > maxX) {
                maxX = x;
            }
            if (y < minY) {
                minY = y;
            }
            if (y > maxY) {
                maxY = y;
            }
        }
        for (Centroid c : centroids) {
            double x = c.getCoordinate(0);
            double y = c.getCoordinate(1);
            if (x < minX) {
                minX = x;
            }
            if (x > maxX) {
                maxX = x;
            }
            if (y < minY) {
                minY = y;
            }
            if (y > maxY) {
                maxY = y;
            }
        }

        double spanX = maxX - minX;
        double spanY = maxY - minY;
        double padX = spanX < 1e-12 ? 1.0 : spanX * 0.08;
        double padY = spanY < 1e-12 ? 1.0 : spanY * 0.08;

        return new double[] {minX - padX, maxX + padX, minY - padY, maxY + padY};
    }

    private static void drawHeader(
            Graphics2D g, String title, int pointCount, int dimensions, KMeansResult result) {
        g.setColor(new Color(25, 25, 25));
        g.setFont(new Font(Font.SANS_SERIF, Font.BOLD, 20));
        g.drawString(title, PLOT_LEFT, 36);

        g.setColor(new Color(80, 80, 80));
        g.setFont(new Font(Font.SANS_SERIF, Font.PLAIN, 13));
        String projectionNote = dimensions > 2
                ? String.format(Locale.US, " (Projected: Dim 0 vs Dim 1 of %dD)", dimensions)
                : "";
        String summary = String.format(
                Locale.US,
                "Points: %d | K: %d | Iterations: %d | Converged: %s | SSE: %.4f%s",
                pointCount,
                result.getCentroids().length,
                result.getIterations(),
                result.isConverged(),
                result.getSse(),
                projectionNote);
        g.drawString(summary, PLOT_LEFT, 62);
    }

    private static void drawGridAndAxes(
            Graphics2D g, int dimensions, double minX, double maxX, double minY, double maxY) {
        g.setColor(new Color(250, 250, 252));
        g.fillRect(PLOT_LEFT, PLOT_TOP, PLOT_WIDTH, PLOT_HEIGHT);

        int ticks = 5;
        g.setFont(new Font(Font.SANS_SERIF, Font.PLAIN, 11));
        FontMetrics fm = g.getFontMetrics();

        for (int t = 0; t <= ticks; t++) {
            double fraction = t / (double) ticks;
            int px = PLOT_LEFT + (int) Math.round(fraction * PLOT_WIDTH);
            int py = PLOT_TOP + PLOT_HEIGHT - (int) Math.round(fraction * PLOT_HEIGHT);

            g.setColor(new Color(225, 228, 232));
            g.drawLine(px, PLOT_TOP, px, PLOT_TOP + PLOT_HEIGHT);
            g.drawLine(PLOT_LEFT, py, PLOT_LEFT + PLOT_WIDTH, py);

            double valX = minX + fraction * (maxX - minX);
            double valY = minY + fraction * (maxY - minY);
            String labelX = formatTick(valX);
            String labelY = formatTick(valY);

            g.setColor(new Color(70, 70, 70));
            g.drawString(labelX, px - fm.stringWidth(labelX) / 2, PLOT_TOP + PLOT_HEIGHT + 18);
            g.drawString(labelY, PLOT_LEFT - fm.stringWidth(labelY) - 8, py + 4);
        }

        g.setColor(new Color(60, 60, 60));
        g.setStroke(new BasicStroke(1.5f));
        g.drawRect(PLOT_LEFT, PLOT_TOP, PLOT_WIDTH, PLOT_HEIGHT);

        g.setFont(new Font(Font.SANS_SERIF, Font.BOLD, 13));
        FontMetrics axisFm = g.getFontMetrics();
        String xLabel = dimensions > 2 ? "Dimension 0 (projected)" : "Dimension 0";
        String yLabel = dimensions > 2 ? "Dimension 1 (projected)" : "Dimension 1";
        g.drawString(
                xLabel,
                PLOT_LEFT + (PLOT_WIDTH - axisFm.stringWidth(xLabel)) / 2,
                PLOT_TOP + PLOT_HEIGHT + 44);

        Graphics2D rotated = (Graphics2D) g.create();
        try {
            rotated.rotate(-Math.PI / 2.0, 24, PLOT_TOP + PLOT_HEIGHT / 2.0);
            rotated.drawString(
                    yLabel,
                    24 - axisFm.stringWidth(yLabel) / 2,
                    PLOT_TOP + PLOT_HEIGHT / 2 + 4);
        } finally {
            rotated.dispose();
        }
    }

    private static void drawPoints(
            Graphics2D g,
            Point[] data,
            int[] assignments,
            int k,
            double minX,
            double maxX,
            double minY,
            double maxY) {
        int diameter = data.length > 5000 ? 4 : 7;
        int radius = diameter / 2;
        int alpha = data.length > 20000 ? 120 : (data.length > 5000 ? 170 : 210);

        Color[] clusterColors = new Color[k];
        for (int c = 0; c < k; c++) {
            Color base = colorForCluster(c);
            clusterColors[c] = new Color(base.getRed(), base.getGreen(), base.getBlue(), alpha);
        }

        for (int i = 0; i < data.length; i++) {
            int cluster = assignments[i];
            g.setColor(clusterColors[cluster]);
            int px = toPixelX(data[i].getCoordinate(0), minX, maxX);
            int py = toPixelY(data[i].getCoordinate(1), minY, maxY);
            g.fillOval(px - radius, py - radius, diameter, diameter);
        }
    }

    private static void drawCentroids(
            Graphics2D g,
            Centroid[] centroids,
            double minX,
            double maxX,
            double minY,
            double maxY) {
        g.setFont(new Font(Font.SANS_SERIF, Font.BOLD, 12));
        for (int c = 0; c < centroids.length; c++) {
            int px = toPixelX(centroids[c].getCoordinate(0), minX, maxX);
            int py = toPixelY(centroids[c].getCoordinate(1), minY, maxY);
            Color color = colorForCluster(c);

            g.setColor(Color.WHITE);
            g.fillOval(px - 10, py - 10, 20, 20);

            g.setColor(color);
            g.fillOval(px - 8, py - 8, 16, 16);

            g.setColor(Color.BLACK);
            g.setStroke(new BasicStroke(2.2f));
            g.drawOval(px - 9, py - 9, 18, 18);
            g.drawLine(px - 5, py - 5, px + 5, py + 5);
            g.drawLine(px - 5, py + 5, px + 5, py - 5);

            g.drawString("C" + c, px + 11, py - 8);
        }
    }

    private static void drawLegend(Graphics2D g, Centroid[] centroids, int[] clusterCounts) {
        g.setColor(new Color(246, 248, 250));
        g.fillRoundRect(LEGEND_LEFT, PLOT_TOP, 270, PLOT_HEIGHT, 10, 10);
        g.setColor(new Color(210, 214, 220));
        g.setStroke(new BasicStroke(1.0f));
        g.drawRoundRect(LEGEND_LEFT, PLOT_TOP, 270, PLOT_HEIGHT, 10, 10);

        g.setColor(new Color(30, 30, 30));
        g.setFont(new Font(Font.SANS_SERIF, Font.BOLD, 14));
        g.drawString("Clusters & Centroids", LEGEND_LEFT + 14, PLOT_TOP + 26);

        int maxShown = Math.min(centroids.length, 13);
        int y = PLOT_TOP + 54;
        for (int c = 0; c < maxShown; c++) {
            Color color = colorForCluster(c);
            g.setColor(color);
            g.fillRect(LEGEND_LEFT + 14, y - 10, 12, 12);
            g.setColor(Color.BLACK);
            g.drawRect(LEGEND_LEFT + 14, y - 10, 12, 12);

            g.setFont(new Font(Font.SANS_SERIF, Font.BOLD, 12));
            String header = String.format(
                    Locale.US,
                    "C%d (%d pts%s)",
                    c,
                    clusterCounts[c],
                    clusterCounts[c] == 0 ? ", empty" : "");
            g.drawString(header, LEGEND_LEFT + 34, y);

            g.setColor(new Color(85, 85, 85));
            g.setFont(new Font(Font.MONOSPACED, Font.PLAIN, 11));
            String coords = String.format(
                    Locale.US,
                    "(%s, %s)",
                    formatTick(centroids[c].getCoordinate(0)),
                    formatTick(centroids[c].getCoordinate(1)));
            g.drawString(coords, LEGEND_LEFT + 34, y + 15);
            y += 37;
        }
        if (centroids.length > maxShown) {
            g.setColor(new Color(90, 90, 90));
            g.setFont(new Font(Font.SANS_SERIF, Font.ITALIC, 12));
            g.drawString(
                    "... +" + (centroids.length - maxShown) + " more clusters",
                    LEGEND_LEFT + 14,
                    y);
        }
    }

    private static Color colorForCluster(int clusterIndex) {
        if (clusterIndex < PALETTE.length) {
            return PALETTE[clusterIndex];
        }
        float hue = ((clusterIndex * 0.61803398875f) % 1.0f);
        return Color.getHSBColor(hue, 0.75f, 0.85f);
    }

    private static int toPixelX(double x, double minX, double maxX) {
        double norm = (x - minX) / (maxX - minX);
        return PLOT_LEFT + (int) Math.round(norm * PLOT_WIDTH);
    }

    private static int toPixelY(double y, double minY, double maxY) {
        double norm = (y - minY) / (maxY - minY);
        return PLOT_TOP + PLOT_HEIGHT - (int) Math.round(norm * PLOT_HEIGHT);
    }

    private static String formatTick(double value) {
        double abs = Math.abs(value);
        if (abs > 0 && (abs >= 10000.0 || abs < 0.01)) {
            return String.format(Locale.US, "%.2e", value);
        }
        return String.format(Locale.US, "%.2f", value);
    }

    private static int[] countAssignments(int[] assignments, int k) {
        int[] counts = new int[k];
        for (int label : assignments) {
            counts[label]++;
        }
        return counts;
    }
}
