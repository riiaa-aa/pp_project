package kmeans;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

/**
 * Reads a numeric text file into {@link Point} objects, one point per line.
 *
 * <p>The project notebook prepares household electricity readings, but the
 * cleaned table is not stored in this repository. This loader reads the file
 * a clustering run can actually consume: rows of finite numbers. A comma, a
 * semicolon, or whitespace may separate the columns. The separator is taken
 * from the first content line and then used for the whole file. A first line
 * that is not entirely numeric, such as {@code x,y}, is treated as a header
 * and skipped. Blank lines and lines that start with {@code #} are skipped.
 *
 * <p>The raw UCI file uses {@code ?} for missing measurements. Those tokens
 * are rejected. Cluster the cleaned numeric export, not the raw missing-value file.
 */
public final class DatasetLoader {

    public Point[] load(String path) throws IOException {
        if (path == null) {
            throw new NullPointerException("path must not be null");
        }
        return load(new File(path));
    }

    public Point[] load(File file) throws IOException {
        if (file == null) {
            throw new NullPointerException("file must not be null");
        }
        BufferedReader reader = new BufferedReader(
                new InputStreamReader(new FileInputStream(file), StandardCharsets.UTF_8));
        try {
            return parse(reader);
        } finally {
            reader.close();
        }
    }

    private Point[] parse(BufferedReader reader) throws IOException {
        List<Point> points = new ArrayList<Point>();
        String separator = null;
        boolean headerStillPossible = true;
        int dimensions = -1;
        String line;
        int lineNumber = 0;
        while ((line = reader.readLine()) != null) {
            lineNumber++;
            String trimmed = line.trim();
            if (trimmed.length() == 0 || trimmed.charAt(0) == '#') {
                continue;
            }
            if (separator == null) {
                separator = separatorIn(trimmed);
            }
            String[] tokens = split(trimmed, separator);
            double[] coordinates = new double[tokens.length];
            int firstErrorIndex = -1;
            String firstErrorMessage = null;
            for (int i = 0; i < tokens.length; i++) {
                try {
                    coordinates[i] = finiteNumber(tokens[i]);
                } catch (IllegalArgumentException ex) {
                    if (firstErrorIndex == -1) {
                        firstErrorIndex = i;
                        firstErrorMessage = ex.getMessage();
                    }
                    if (!headerStillPossible) {
                        throw new IllegalArgumentException(
                                "line " + lineNumber + ": " + ex.getMessage());
                    }
                }
            }
            if (firstErrorIndex != -1) {
                if (headerStillPossible && isHeaderRow(tokens)) {
                    headerStillPossible = false;
                    continue;
                }
                throw new IllegalArgumentException(
                        "line " + lineNumber + ": " + firstErrorMessage);
            }
            headerStillPossible = false;
            if (coordinates.length == 0) {
                throw new IllegalArgumentException("line " + lineNumber + " has no values");
            }
            if (dimensions == -1) {
                dimensions = coordinates.length;
            } else if (coordinates.length != dimensions) {
                throw new IllegalArgumentException(
                        "line " + lineNumber + " has dimension " + coordinates.length
                                + " but expected " + dimensions);
            }
            points.add(new Point(coordinates));
        }
        if (points.isEmpty()) {
            throw new IllegalArgumentException("dataset must contain at least one point");
        }
        return points.toArray(new Point[points.size()]);
    }

    private static String separatorIn(String line) {
        if (line.indexOf(';') >= 0) {
            return ";";
        }
        if (line.indexOf(',') >= 0) {
            return ",";
        }
        return "\\s+";
    }

    private static String[] split(String line, String separator) {
        if ("\\s+".equals(separator)) {
            return line.trim().split("\\s+");
        }
        return line.split(separator, -1);
    }

    private static double finiteNumber(String token) {
        if (token == null || token.trim().length() == 0) {
            throw new IllegalArgumentException("missing value");
        }
        double value;
        try {
            value = Double.parseDouble(token.trim());
        } catch (NumberFormatException ex) {
            throw new IllegalArgumentException("value '" + token + "' is not a number");
        }
        if (Double.isNaN(value) || Double.isInfinite(value)) {
            throw new IllegalArgumentException("value '" + token + "' must be finite");
        }
        return value;
    }

    /**
     * Returns {@code true} only when every token looks like a text column label
     * rather than a missing value, empty field, or numeric/non-finite token.
     */
    private static boolean isHeaderRow(String[] tokens) {
        if (tokens.length == 0) {
            return false;
        }
        for (int i = 0; i < tokens.length; i++) {
            String token = tokens[i] == null ? "" : tokens[i].trim();
            if (token.isEmpty() || "?".equals(token)) {
                return false;
            }
            try {
                Double.parseDouble(token);
                return false;
            } catch (NumberFormatException expectedForHeaderText) {
                // Non-numeric header label token.
            }
        }
        return true;
    }
}
