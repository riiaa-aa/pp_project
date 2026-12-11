package kmeans;

import java.io.IOException;
import java.io.PrintStream;
import java.util.Locale;

/**
 * Runnable CLI experiment entry point for sequential and parallel K-Means.
 */
public final class KMeansExperiment {

    static final Mode DEFAULT_MODE = Mode.SEQUENTIAL;
    static final KMeansConfig.InitMethod DEFAULT_INIT_METHOD = KMeansConfig.InitMethod.RANDOM;
    static final int DEFAULT_K = 3;
    static final int DEFAULT_MAX_ITERATIONS = 100;
    static final double DEFAULT_TOLERANCE = 1e-6;
    static final long DEFAULT_SEED = 42L;
    static final int DEFAULT_THRESHOLD = KMeansConfig.DEFAULT_PARALLEL_THRESHOLD;

    private KMeansExperiment() {
    }

    public static void main(String[] args) {
        int exitCode = execute(args, System.out, System.err);
        if (exitCode != 0) {
            System.exit(exitCode);
        }
    }

    /**
     * Executes the CLI workflow using the provided streams and returns a process
     * exit code without calling {@code System.exit}.
     */
    static int execute(String[] args, PrintStream out, PrintStream err) {
        if (out == null) {
            throw new NullPointerException("out must not be null");
        }
        if (err == null) {
            throw new NullPointerException("err must not be null");
        }
        try {
            ExperimentOptions options = parseArgs(args);
            if (options.isHelp()) {
                out.println(usageText());
                return 0;
            }
            ExperimentOutcome outcome = runExperiment(options);
            out.print(formatReport(outcome));
            if (options.getPlotPath() != null) {
                String plotTitle = options.getMode().displayName()
                        + " (" + options.getDataPath() + ")";
                ClusterVisualizer.savePng(
                        outcome.getData(),
                        outcome.getResult(),
                        plotTitle,
                        options.getPlotPath());
                out.println("Plot saved        : " + options.getPlotPath());
            }
            return 0;
        } catch (IllegalArgumentException | NullPointerException | IOException ex) {
            err.println("Error: " + ex.getMessage());
            err.println();
            err.println(usageText());
            return 1;
        }
    }

    /** Parses and validates command-line arguments into immutable options. */
    static ExperimentOptions parseArgs(String[] args) {
        if (args == null) {
            throw new NullPointerException("args must not be null");
        }

        String dataPath = null;
        Mode mode = DEFAULT_MODE;
        KMeansConfig.InitMethod initMethod = DEFAULT_INIT_METHOD;
        int k = DEFAULT_K;
        int maxIterations = DEFAULT_MAX_ITERATIONS;
        double tolerance = DEFAULT_TOLERANCE;
        long seed = DEFAULT_SEED;
        int threshold = DEFAULT_THRESHOLD;
        String plotPath = null;
        boolean help = false;

        for (int i = 0; i < args.length; i++) {
            String arg = args[i];
            if (arg == null) {
                throw new IllegalArgumentException("argument at index " + i + " must not be null");
            }
            switch (arg) {
                case "--help":
                    help = true;
                    break;
                case "--data":
                    dataPath = nextValue(args, ++i, "--data");
                    if (dataPath.trim().isEmpty()) {
                        throw new IllegalArgumentException("missing value for option --data");
                    }
                    break;
                case "--mode":
                    mode = parseMode(nextValue(args, ++i, "--mode"));
                    break;
                case "--init":
                    initMethod = parseInitMethod(nextValue(args, ++i, "--init"));
                    break;
                case "--k":
                    k = parseInt(nextValue(args, ++i, "--k"), "--k");
                    break;
                case "--max-iterations":
                    maxIterations = parseInt(
                            nextValue(args, ++i, "--max-iterations"), "--max-iterations");
                    break;
                case "--tolerance":
                    tolerance = parseDouble(nextValue(args, ++i, "--tolerance"), "--tolerance");
                    break;
                case "--seed":
                    seed = parseLong(nextValue(args, ++i, "--seed"), "--seed");
                    break;
                case "--threshold":
                    threshold = parseInt(nextValue(args, ++i, "--threshold"), "--threshold");
                    break;
                case "--plot":
                    plotPath = nextValue(args, ++i, "--plot");
                    if (plotPath.trim().isEmpty()) {
                        throw new IllegalArgumentException("missing value for option --plot");
                    }
                    break;
                default:
                    throw new IllegalArgumentException("unknown option: " + arg);
            }
        }

        if (help) {
            return ExperimentOptions.helpRequested();
        }
        if (dataPath == null) {
            throw new IllegalArgumentException("missing required option --data <path>");
        }

        KMeansConfig config = new KMeansConfig(
                k, maxIterations, tolerance, seed, threshold, initMethod);
        return new ExperimentOptions(dataPath, mode, config, plotPath, false);
    }

    /** Loads the dataset, runs the configured algorithm, and times {@code fit(data)}. */
    static ExperimentOutcome runExperiment(ExperimentOptions options) throws IOException {
        if (options == null) {
            throw new NullPointerException("options must not be null");
        }
        if (options.isHelp()) {
            throw new IllegalArgumentException("cannot run experiment when help is requested");
        }

        Point[] data = new DatasetLoader().load(options.getDataPath());
        int dimensions = data[0].getDimensions();
        KMeansConfig config = options.getConfig();

        KMeansResult result;
        long elapsedNanos;
        if (options.getMode() == Mode.SEQUENTIAL) {
            KMeans model = new SequentialKMeans(config);
            long startNanos = System.nanoTime();
            result = model.fit(data);
            elapsedNanos = System.nanoTime() - startNanos;
        } else {
            try (ParallelKMeans parallel = new ParallelKMeans(config)) {
                KMeans model = parallel;
                long startNanos = System.nanoTime();
                result = model.fit(data);
                elapsedNanos = System.nanoTime() - startNanos;
            }
        }

        return new ExperimentOutcome(
                options, data, data.length, dimensions, elapsedNanos, result);
    }

    /** Formats all configuration, timing, cluster, and centroid details for display. */
    static String formatReport(ExperimentOutcome outcome) {
        if (outcome == null) {
            throw new NullPointerException("outcome must not be null");
        }

        ExperimentOptions options = outcome.getOptions();
        KMeansConfig config = options.getConfig();
        KMeansResult result = outcome.getResult();
        Centroid[] centroids = result.getCentroids();
        int[] clusterCounts = countAssignments(result.getAssignments(), centroids.length);

        StringBuilder sb = new StringBuilder();
        sb.append("=== K-Means Experiment Results ===").append(System.lineSeparator());
        sb.append("Algorithm         : ").append(options.getMode().displayName())
                .append(System.lineSeparator());
        sb.append("Initialization    : ").append(formatInitMethod(config.getInitMethod()))
                .append(System.lineSeparator());
        sb.append("Dataset           : ").append(options.getDataPath())
                .append(System.lineSeparator());
        sb.append("Points            : ").append(outcome.getPointCount())
                .append(System.lineSeparator());
        sb.append("Dimensions        : ").append(outcome.getDimensions())
                .append(System.lineSeparator());
        sb.append("K                 : ").append(config.getK())
                .append(System.lineSeparator());
        sb.append("Max iterations    : ").append(config.getMaxIterations())
                .append(System.lineSeparator());
        sb.append(String.format(Locale.US, "Tolerance         : %g%n", config.getTolerance()));
        sb.append("Seed              : ").append(config.getSeed())
                .append(System.lineSeparator());
        sb.append("Parallel threshold: ").append(config.getParallelThreshold())
                .append(System.lineSeparator());
        sb.append(String.format(
                Locale.US, "Execution time    : %.3f ms%n", outcome.getElapsedMillis()));
        sb.append("Iterations        : ").append(result.getIterations())
                .append(System.lineSeparator());
        sb.append("Converged         : ").append(result.isConverged())
                .append(System.lineSeparator());
        sb.append(String.format(Locale.US, "SSE               : %.6f%n", result.getSse()));
        sb.append("Empty cluster upd.: ").append(result.getEmptyClusterUpdates())
                .append(System.lineSeparator());
        sb.append("Final centroids   :").append(System.lineSeparator());
        for (int c = 0; c < centroids.length; c++) {
            sb.append("  Cluster ").append(c)
                    .append(" (").append(clusterCounts[c]).append(" points): ")
                    .append(formatCentroid(centroids[c]))
                    .append(System.lineSeparator());
        }
        return sb.toString();
    }

    static String usageText() {
        String nl = System.lineSeparator();
        return "Usage: java -cp out kmeans.KMeansExperiment --data <path> [options]" + nl
                + "Options:" + nl
                + "  --data <path>             Path to numeric dataset file (required)" + nl
                + "  --mode <sequential|parallel>  Execution mode (default: sequential)" + nl
                + "  --init <random|kmeans++>  Centroid initialization (default: random)" + nl
                + "  --k <int>                 Number of clusters >= 1 (default: "
                + DEFAULT_K + ")" + nl
                + "  --max-iterations <int>    Maximum iterations >= 1 (default: "
                + DEFAULT_MAX_ITERATIONS + ")" + nl
                + "  --tolerance <double>      Convergence tolerance >= 0 (default: "
                + DEFAULT_TOLERANCE + ")" + nl
                + "  --seed <long>             Random seed for initialization (default: "
                + DEFAULT_SEED + ")" + nl
                + "  --threshold <int>         Fork/Join threshold >= 1 (default: "
                + DEFAULT_THRESHOLD + ")" + nl
                + "  --plot <output.png>       Optional PNG scatter plot output path" + nl
                + "  --help                    Show this help message";
    }

    private static String nextValue(String[] args, int valueIndex, String optionName) {
        if (valueIndex >= args.length || args[valueIndex] == null) {
            throw new IllegalArgumentException("missing value for option " + optionName);
        }
        return args[valueIndex];
    }

    private static Mode parseMode(String value) {
        String normalized = value.trim().toLowerCase(Locale.ROOT);
        if ("sequential".equals(normalized)) {
            return Mode.SEQUENTIAL;
        }
        if ("parallel".equals(normalized)) {
            return Mode.PARALLEL;
        }
        throw new IllegalArgumentException(
                "invalid mode '" + value + "': expected 'sequential' or 'parallel'");
    }

    private static KMeansConfig.InitMethod parseInitMethod(String value) {
        String normalized = value.trim().toLowerCase(Locale.ROOT);
        if ("random".equals(normalized)) {
            return KMeansConfig.InitMethod.RANDOM;
        }
        if ("kmeans++".equals(normalized)) {
            return KMeansConfig.InitMethod.KMEANS_PLUS_PLUS;
        }
        throw new IllegalArgumentException(
                "invalid init method '" + value + "': expected 'random' or 'kmeans++'");
    }

    private static String formatInitMethod(KMeansConfig.InitMethod initMethod) {
        return initMethod == KMeansConfig.InitMethod.KMEANS_PLUS_PLUS
                ? "kmeans++ (K-Means++)"
                : "random (Fisher-Yates)";
    }

    private static int parseInt(String value, String optionName) {
        try {
            return Integer.parseInt(value.trim());
        } catch (NumberFormatException ex) {
            throw new IllegalArgumentException(
                    "invalid integer for " + optionName + ": '" + value + "'");
        }
    }

    private static long parseLong(String value, String optionName) {
        try {
            return Long.parseLong(value.trim());
        } catch (NumberFormatException ex) {
            throw new IllegalArgumentException(
                    "invalid integer for " + optionName + ": '" + value + "'");
        }
    }

    private static double parseDouble(String value, String optionName) {
        try {
            return Double.parseDouble(value.trim());
        } catch (NumberFormatException ex) {
            throw new IllegalArgumentException(
                    "invalid number for " + optionName + ": '" + value + "'");
        }
    }

    private static int[] countAssignments(int[] assignments, int k) {
        int[] counts = new int[k];
        for (int label : assignments) {
            counts[label]++;
        }
        return counts;
    }

    private static String formatCentroid(Centroid centroid) {
        StringBuilder sb = new StringBuilder("[");
        for (int d = 0; d < centroid.getDimensions(); d++) {
            if (d > 0) {
                sb.append(", ");
            }
            sb.append(String.format(Locale.US, "%.6f", centroid.getCoordinate(d)));
        }
        sb.append(']');
        return sb.toString();
    }

    enum Mode {
        SEQUENTIAL("Sequential (SequentialKMeans)"),
        PARALLEL("Parallel (ParallelKMeans)");

        private final String displayName;

        Mode(String displayName) {
            this.displayName = displayName;
        }

        String displayName() {
            return displayName;
        }
    }

    static final class ExperimentOptions {
        private final String dataPath;
        private final Mode mode;
        private final KMeansConfig config;
        private final String plotPath;
        private final boolean help;

        private ExperimentOptions(
                String dataPath, Mode mode, KMeansConfig config, String plotPath, boolean help) {
            this.dataPath = dataPath;
            this.mode = mode;
            this.config = config;
            this.plotPath = plotPath;
            this.help = help;
        }

        static ExperimentOptions helpRequested() {
            return new ExperimentOptions(null, DEFAULT_MODE, null, null, true);
        }

        String getDataPath() {
            return dataPath;
        }

        Mode getMode() {
            return mode;
        }

        KMeansConfig getConfig() {
            return config;
        }

        String getPlotPath() {
            return plotPath;
        }

        boolean isHelp() {
            return help;
        }
    }

    static final class ExperimentOutcome {
        private final ExperimentOptions options;
        private final Point[] data;
        private final int pointCount;
        private final int dimensions;
        private final long elapsedNanos;
        private final KMeansResult result;

        ExperimentOutcome(
                ExperimentOptions options,
                int pointCount,
                int dimensions,
                long elapsedNanos,
                KMeansResult result) {
            this(options, null, pointCount, dimensions, elapsedNanos, result);
        }

        ExperimentOutcome(
                ExperimentOptions options,
                Point[] data,
                int pointCount,
                int dimensions,
                long elapsedNanos,
                KMeansResult result) {
            this.options = options;
            this.data = data;
            this.pointCount = pointCount;
            this.dimensions = dimensions;
            this.elapsedNanos = elapsedNanos;
            this.result = result;
        }

        ExperimentOptions getOptions() {
            return options;
        }

        Point[] getData() {
            return data;
        }

        int getPointCount() {
            return pointCount;
        }

        int getDimensions() {
            return dimensions;
        }

        long getElapsedNanos() {
            return elapsedNanos;
        }

        double getElapsedMillis() {
            return elapsedNanos / 1_000_000.0;
        }

        KMeansResult getResult() {
            return result;
        }
    }
}
