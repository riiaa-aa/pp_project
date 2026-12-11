package kmeans;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.io.PrintStream;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;

/**
 * Verification harness for {@link KMeansExperiment}.
 */
public final class KMeansExperimentSelfCheck {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        testValidSequentialExecution();
        testValidParallelExecution();
        testDefaultsWhenOptionalArgsOmitted();
        testInvalidMode();
        testMissingDataset();
        testInvalidNumericArguments();
        testKGreaterThanDatasetSize();
        testMissingArgumentValues();
        testUnknownOptions();
        testHelpOutput();
        testResultFormatting();
        testInitOption();

        System.out.println();
        System.out.println("==============================");
        System.out.println("PASSED: " + passed);
        System.out.println("FAILED: " + failed);
        System.out.println("==============================");

        if (failed > 0) {
            System.out.println("EXPERIMENT CHECKS FAILED");
            System.exit(1);
        }
        System.out.println("ALL EXPERIMENT CHECKS PASSED");
    }

    private static void testValidSequentialExecution() {
        File csv = null;
        File k1Csv = null;
        try {
            csv = writeTempDataset(
                    "x,y\n0,0\n0,1\n1,0\n1,1\n10,10\n10,11\n11,10\n11,11\n");

            CliRun run = runCli(new String[] {
                    "--data", csv.getAbsolutePath(),
                    "--mode", "sequential",
                    "--k", "2",
                    "--max-iterations", "50",
                    "--tolerance", "1e-9",
                    "--seed", "7",
                    "--threshold", "2"
            });

            Point[] loaded = new DatasetLoader().load(csv);
            KMeansResult expected = new SequentialKMeans(
                    new KMeansConfig(2, 50, 1e-9, 7L, 2)).fit(loaded);
            String expectedSse = String.format(java.util.Locale.US, "%.6f", expected.getSse());

            check(run.exitCode == 0, "valid sequential CLI execution exits with 0");
            check(run.err.isEmpty(), "valid sequential CLI execution produces no stderr");
            check(run.out.contains("Sequential (SequentialKMeans)"),
                    "sequential output identifies SequentialKMeans");
            check(run.out.contains("Points            : 8")
                            && run.out.contains("Dimensions        : 2"),
                    "sequential output reports 8 points and 2 dimensions");
            check(run.out.contains("Converged         : true"),
                    "sequential output reports convergence");
            check(run.out.contains(expectedSse),
                    "sequential output reports expected SSE " + expectedSse);

            k1Csv = writeTempDataset("0,0\n0,2\n2,0\n2,2\n");
            CliRun k1Run = runCli(new String[] {
                    "--data", k1Csv.getAbsolutePath(),
                    "--mode", "sequential",
                    "--k", "1",
                    "--max-iterations", "10",
                    "--tolerance", "1e-9",
                    "--seed", "1"
            });
            check(k1Run.exitCode == 0 && k1Run.out.contains("SSE               : 8.000000"),
                    "sequential K=1 run reports exact SSE 8.000000");
            check(k1Run.out.contains("Cluster 0 (4 points): [1.000000, 1.000000]"),
                    "sequential K=1 run reports exact 4-point centroid [1.000000, 1.000000]");
        } catch (IOException ex) {
            check(false, "failed to prepare sequential test dataset: " + ex.getMessage());
        } finally {
            deleteQuietly(csv);
            deleteQuietly(k1Csv);
        }
    }

    private static void testValidParallelExecution() {
        File csv = null;
        try {
            csv = writeTempDataset(
                    "0,0\n0,1\n1,0\n1,1\n10,10\n10,11\n11,10\n11,11\n");

            String[] seqArgs = {
                    "--data", csv.getAbsolutePath(),
                    "--mode", "sequential",
                    "--k", "2",
                    "--max-iterations", "50",
                    "--tolerance", "1e-9",
                    "--seed", "7",
                    "--threshold", "2"
            };
            String[] parArgs = {
                    "--data", csv.getAbsolutePath(),
                    "--mode", "parallel",
                    "--k", "2",
                    "--max-iterations", "50",
                    "--tolerance", "1e-9",
                    "--seed", "7",
                    "--threshold", "2"
            };

            KMeansExperiment.ExperimentOutcome seqOutcome =
                    KMeansExperiment.runExperiment(KMeansExperiment.parseArgs(seqArgs));
            KMeansExperiment.ExperimentOutcome parOutcome =
                    KMeansExperiment.runExperiment(KMeansExperiment.parseArgs(parArgs));

            check(seqOutcome.getElapsedNanos() >= 0 && parOutcome.getElapsedNanos() >= 0,
                    "both sequential and parallel outcomes record non-negative elapsed nanos");
            check(sameAssignments(
                    seqOutcome.getResult().getAssignments(),
                    parOutcome.getResult().getAssignments()),
                    "parallel experiment assignments match sequential assignments");
            check(Math.abs(seqOutcome.getResult().getSse() - parOutcome.getResult().getSse()) < 1e-9,
                    "parallel experiment SSE matches sequential SSE");

            CliRun parCli = runCli(parArgs);
            check(parCli.exitCode == 0 && parCli.err.isEmpty(),
                    "valid parallel CLI execution exits with 0 and no stderr");
            check(parCli.out.contains("Parallel (ParallelKMeans)"),
                    "parallel output identifies ParallelKMeans");
            check(parCli.out.contains("Parallel threshold: 2"),
                    "parallel output reports parallel threshold");
        } catch (IOException ex) {
            check(false, "failed to prepare parallel test dataset: " + ex.getMessage());
        } finally {
            deleteQuietly(csv);
        }
    }

    private static void testDefaultsWhenOptionalArgsOmitted() {
        File csv = null;
        try {
            csv = writeTempDataset("0,0\n1,1\n10,10\n11,11\n20,20\n");

            KMeansExperiment.ExperimentOptions options =
                    KMeansExperiment.parseArgs(new String[] {"--data", csv.getAbsolutePath()});
            check(options.getMode() == KMeansExperiment.Mode.SEQUENTIAL,
                    "default mode is sequential");
            check(options.getConfig().getK() == 3
                            && options.getConfig().getMaxIterations() == 100
                            && options.getConfig().getSeed() == 42L
                            && options.getConfig().getParallelThreshold() == 1000,
                    "default config values are applied when optional flags are omitted");

            CliRun run = runCli(new String[] {"--data", csv.getAbsolutePath()});
            check(run.exitCode == 0, "experiment runs cleanly with only --data provided");
        } catch (IOException ex) {
            check(false, "failed to prepare defaults test dataset: " + ex.getMessage());
        } finally {
            deleteQuietly(csv);
        }
    }

    private static void testInvalidMode() {
        CliRun run = runCli(new String[] {"--data", "points.csv", "--mode", "distributed"});
        check(run.exitCode != 0, "invalid mode returns non-zero exit code");
        check(run.err.contains("invalid mode"), "invalid mode prints clear error message");
    }

    private static void testMissingDataset() {
        CliRun missingFile = runCli(new String[] {
                "--data", "nonexistent-kmeans-dataset-12345.csv", "--k", "2"
        });
        check(missingFile.exitCode != 0, "missing dataset file returns non-zero exit code");
        check(missingFile.err.contains("Error:"), "missing dataset file prints error to stderr");

        CliRun missingFlag = runCli(new String[] {"--k", "2"});
        check(missingFlag.exitCode != 0, "omitted --data flag returns non-zero exit code");
        check(missingFlag.err.contains("--data"), "omitted --data flag mentions --data");
    }

    private static void testInvalidNumericArguments() {
        String[][] badCases = {
                {"--data", "points.csv", "--k", "abc"},
                {"--data", "points.csv", "--k", "0"},
                {"--data", "points.csv", "--max-iterations", "zero"},
                {"--data", "points.csv", "--max-iterations", "-3"},
                {"--data", "points.csv", "--tolerance", "not-a-number"},
                {"--data", "points.csv", "--tolerance", "NaN"},
                {"--data", "points.csv", "--tolerance", "-0.1"},
                {"--data", "points.csv", "--seed", "xyz"},
                {"--data", "points.csv", "--threshold", "0"},
                {"--data", "points.csv", "--threshold", "1.5"}
        };

        for (String[] badArgs : badCases) {
            CliRun run = runCli(badArgs);
            check(run.exitCode != 0 && run.err.contains("Error:"),
                    "invalid numeric option rejected cleanly: " + String.join(" ", badArgs));
        }
    }

    private static void testKGreaterThanDatasetSize() {
        File csv = null;
        try {
            csv = writeTempDataset("0,0\n1,1\n");
            CliRun run = runCli(new String[] {
                    "--data", csv.getAbsolutePath(), "--k", "5", "--mode", "parallel"
            });
            check(run.exitCode != 0, "K > dataset size returns non-zero exit code");
            check(run.err.contains("cannot exceed the number of points"),
                    "K > dataset size reports clear message");
        } catch (IOException ex) {
            check(false, "failed to prepare K>N test dataset: " + ex.getMessage());
        } finally {
            deleteQuietly(csv);
        }
    }

    private static void testMissingArgumentValues() {
        String[][] missingValues = {
                {"--data"},
                {"--data", ""},
                {"--mode"},
                {"--k"},
                {"--max-iterations"},
                {"--tolerance"},
                {"--seed"},
                {"--threshold"}
        };

        for (String[] badArgs : missingValues) {
            CliRun run = runCli(badArgs);
            check(run.exitCode != 0 && run.err.contains("missing value"),
                    "missing option value rejected: " + String.join(" ", badArgs));
        }
    }

    private static void testUnknownOptions() {
        CliRun unknownFlag = runCli(new String[] {"--data", "points.csv", "--bogus", "1"});
        check(unknownFlag.exitCode != 0 && unknownFlag.err.contains("unknown option"),
                "unknown flag is rejected");

        CliRun positional = runCli(new String[] {"points.csv"});
        check(positional.exitCode != 0 && positional.err.contains("unknown option"),
                "unexpected positional argument is rejected");
    }

    private static void testHelpOutput() {
        CliRun helpOnly = runCli(new String[] {"--help"});
        check(helpOnly.exitCode == 0, "--help exits with 0");
        check(helpOnly.err.isEmpty(), "--help writes nothing to stderr");
        check(helpOnly.out.contains("--data")
                        && helpOnly.out.contains("--mode")
                        && helpOnly.out.contains("--k")
                        && helpOnly.out.contains("--max-iterations")
                        && helpOnly.out.contains("--tolerance")
                        && helpOnly.out.contains("--seed")
                        && helpOnly.out.contains("--threshold")
                        && helpOnly.out.contains("--help"),
                "--help prints all supported options");
    }

    private static void testResultFormatting() {
        KMeansExperiment.ExperimentOptions options = KMeansExperiment.parseArgs(new String[] {
                "--data", "sample-3d.csv",
                "--mode", "parallel",
                "--k", "3",
                "--max-iterations", "25",
                "--tolerance", "0.001",
                "--seed", "99",
                "--threshold", "4"
        });
        Centroid[] centroids = {
                new Centroid(new double[] {1.0, 2.0, 3.0}),
                new Centroid(new double[] {5.0, 5.0, 5.0}),
                new Centroid(new double[] {10.0, 11.0, 12.0})
        };
        int[] assignments = {0, 0, 2, 2, 2};
        KMeansResult result = new KMeansResult(centroids, assignments, 4, true, 1.25, 4);
        KMeansExperiment.ExperimentOutcome outcome =
                new KMeansExperiment.ExperimentOutcome(options, 5, 3, 2_500_000L, result);

        String report = KMeansExperiment.formatReport(outcome);
        check(report.contains("Algorithm         : Parallel (ParallelKMeans)"),
                "formatted report contains selected algorithm");
        check(report.contains("Dataset           : sample-3d.csv"),
                "formatted report contains dataset path");
        check(report.contains("Points            : 5"),
                "formatted report contains point count");
        check(report.contains("Dimensions        : 3"),
                "formatted report contains dimension count");
        check(report.contains("K                 : 3"),
                "formatted report contains K");
        check(report.contains("Max iterations    : 25"),
                "formatted report contains max iterations");
        check(report.contains("Tolerance         : 0.001"),
                "formatted report contains tolerance");
        check(report.contains("Seed              : 99"),
                "formatted report contains seed");
        check(report.contains("Parallel threshold: 4"),
                "formatted report contains parallel threshold");
        check(report.contains("Execution time    : 2.500 ms"),
                "formatted report contains execution time in ms");
        check(report.contains("Iterations        : 4"),
                "formatted report contains iterations");
        check(report.contains("Converged         : true"),
                "formatted report contains convergence status");
        check(report.contains("SSE               : 1.250000"),
                "formatted report contains SSE");
        check(report.contains("Empty cluster upd.: 4"),
                "formatted report contains empty cluster updates");
        check(report.contains("Cluster 0 (2 points): [1.000000, 2.000000, 3.000000]"),
                "formatted report contains cluster 0 count and coordinates");
        check(report.contains("Cluster 1 (0 points): [5.000000, 5.000000, 5.000000]"),
                "formatted report contains empty cluster 1 count and retained coordinates");
        check(report.contains("Cluster 2 (3 points): [10.000000, 11.000000, 12.000000]"),
                "formatted report contains cluster 2 count and coordinates");
    }

    private static void testInitOption() {
        File csv = null;
        try {
            csv = writeTempDataset(
                    "0,0\n0,1\n1,0\n1,1\n20,20\n20,21\n21,20\n21,21\n");

            KMeansExperiment.ExperimentOptions defaultOpts =
                    KMeansExperiment.parseArgs(new String[] {"--data", csv.getAbsolutePath()});
            check(defaultOpts.getConfig().getInitMethod() == KMeansConfig.InitMethod.RANDOM,
                    "omitting --init defaults to RANDOM");

            CliRun randomRun = runCli(new String[] {
                    "--data", csv.getAbsolutePath(),
                    "--mode", "sequential",
                    "--init", "random",
                    "--k", "2",
                    "--seed", "42"
            });
            check(randomRun.exitCode == 0 && randomRun.out.contains("random (Fisher-Yates)"),
                    "--init random runs cleanly and reports random initialization");

            CliRun kppRun = runCli(new String[] {
                    "--data", csv.getAbsolutePath(),
                    "--mode", "parallel",
                    "--init", "kmeans++",
                    "--k", "2",
                    "--seed", "42",
                    "--threshold", "2"
            });
            check(kppRun.exitCode == 0 && kppRun.out.contains("kmeans++ (K-Means++)"),
                    "--init kmeans++ runs cleanly in parallel mode and reports K-Means++");

            CliRun badInit = runCli(new String[] {
                    "--data", csv.getAbsolutePath(), "--init", "unknown"
            });
            check(badInit.exitCode != 0 && badInit.err.contains("invalid init method"),
                    "invalid --init value returns non-zero exit code with clear message");

            CliRun missingInitVal = runCli(new String[] {
                    "--data", csv.getAbsolutePath(), "--init"
            });
            check(missingInitVal.exitCode != 0 && missingInitVal.err.contains("missing value"),
                    "missing --init value returns non-zero exit code");

            CliRun helpRun = runCli(new String[] {"--help"});
            check(helpRun.out.contains("--init"), "--help documents --init option");
        } catch (IOException ex) {
            check(false, "failed to prepare --init test dataset: " + ex.getMessage());
        } finally {
            deleteQuietly(csv);
        }
    }

    private static CliRun runCli(String[] args) {
        ByteArrayOutputStream outBytes = new ByteArrayOutputStream();
        ByteArrayOutputStream errBytes = new ByteArrayOutputStream();
        PrintStream out = new PrintStream(outBytes, true, StandardCharsets.UTF_8);
        PrintStream err = new PrintStream(errBytes, true, StandardCharsets.UTF_8);
        int exitCode = KMeansExperiment.execute(args, out, err);
        return new CliRun(
                exitCode,
                outBytes.toString(StandardCharsets.UTF_8),
                errBytes.toString(StandardCharsets.UTF_8));
    }

    private static File writeTempDataset(String contents) throws IOException {
        File temp = File.createTempFile("kmeans-experiment", ".csv");
        PrintWriter writer = new PrintWriter(
                new OutputStreamWriter(new FileOutputStream(temp), StandardCharsets.UTF_8));
        try {
            writer.print(contents);
        } finally {
            writer.close();
        }
        return temp;
    }

    private static void deleteQuietly(File file) {
        if (file != null && file.exists()) {
            file.delete();
        }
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

    private static void check(boolean condition, String message) {
        if (condition) {
            passed++;
            System.out.println("PASS: " + message);
        } else {
            failed++;
            System.out.println("FAIL: " + message);
        }
    }

    private static final class CliRun {
        final int exitCode;
        final String out;
        final String err;

        CliRun(int exitCode, String out, String err) {
            this.exitCode = exitCode;
            this.out = out;
            this.err = err;
        }
    }
}
