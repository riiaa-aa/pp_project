# Parallel K-Means Clustering with Fork/Join



## Project Overview



This project implements K-Means clustering in Java using both sequential execution and parallel processing with the Fork/Join framework.



It supports configurable clustering parameters, multiple initialization strategies, performance benchmarking, and 2D cluster visualization.



## Features



\- Sequential K-Means implementation.

\- Parallel K-Means implementation using Java Fork/Join.

\- Configurable number of clusters (K), maximum iterations, tolerance, random seed, and parallel threshold.

\- Random centroid initialization.

\- K-Means++ initialization.

\- Sum of Squared Errors (SSE) calculation.

\- Empty-cluster handling.

\- Sequential and parallel experiment execution.

\- Benchmarking across different dataset sizes, dimensions, K values, and thresholds.

\- CSV export of benchmark results.

\- 2D cluster visualization saved as a PNG image.



## Technologies



\- Java 17

\- Fork/Join Framework

\- Java AWT and BufferedImage for visualization

\- Git and GitHub

\- IDE: Antigravity



No external Java libraries are required.



## Project Structure



```text

pp\_project/

├── src/

│   ├── main/java/kmeans/

│   │   ├── Point.java

│   │   ├── Centroid.java

│   │   ├── Cluster.java

│   │   ├── KMeans.java

│   │   ├── KMeansConfig.java

│   │   ├── KMeansResult.java

│   │   ├── DatasetLoader.java

│   │   ├── SequentialKMeans.java

│   │   ├── ParallelKMeans.java

│   │   ├── KMeansAssignTask.java

│   │   ├── KMeansSupport.java

│   │   ├── KMeansExperiment.java

│   │   ├── KMeansBenchmark.java

│   │   └── ClusterVisualizer.java

│   └── test/java/kmeans/

│       ├── SequentialKMeansSelfCheck.java

│       ├── ParallelKMeansSelfCheck.java

│       ├── KMeansExperimentSelfCheck.java

│       └── ClusterVisualizerSelfCheck.java

├── benchmark\_results.csv

├── dataset.ipynb

├── clusters.png

├── README.md

└── .gitignore

```



## Requirements



\- JDK 17 or later.

\- A cleaned numeric CSV dataset for running experiments.



The `dataset.ipynb` notebook contains the dataset preparation workflow. Prepare and export a cleaned CSV file before using it with the Java experiment runner.



The Java dataset loader expects numeric data in CSV format. Do not use the original raw dataset containing missing-value markers without preprocessing it first.



## Compilation



From the project root directory:



```bash

mkdir -p out



find src/main/java src/test/java -name "\*.java" -print0 | xargs -0 javac --release 17 -d out

```



## Running the Tests



Run the four self-check suites:



```bash

java -cp out kmeans.SequentialKMeansSelfCheck



java -cp out kmeans.ParallelKMeansSelfCheck



java -cp out kmeans.KMeansExperimentSelfCheck



java -cp out kmeans.ClusterVisualizerSelfCheck

```



## Running Experiments



General command:



```bash

java -cp out kmeans.KMeansExperiment --data <dataset.csv> \[options]

```



Available options:



| Option | Description |

|---|---|

| `--data` | Required input CSV dataset |

| `--mode` | `sequential` or `parallel` |

| `--init` | `random` or `kmeans++` |

| `--k` | Number of clusters |

| `--max-iterations` | Maximum iterations |

| `--tolerance` | Convergence tolerance |

| `--seed` | Random seed |

| `--threshold` | Fork/Join parallel threshold |

| `--plot` | Output PNG visualization path |

| `--help` | Display usage information |



### Example: Sequential Execution



```bash

java -cp out kmeans.KMeansExperiment --data path/to/dataset.csv --mode sequential --k 3 --seed 7

```



### Example: Parallel Execution



```bash

java -cp out kmeans.KMeansExperiment --data path/to/dataset.csv --mode parallel --k 3 --seed 7 --threshold 500

```



### Example: K-Means++ with Visualization



```bash

java -cp out kmeans.KMeansExperiment --data path/to/dataset.csv --mode parallel --init kmeans++ --k 3 --seed 7 --threshold 500 --plot clusters.png

```



The visualization is generated after the clustering execution and is not included in the algorithm's execution-time measurement.



## Benchmarking



The benchmark runner evaluates performance across multiple configurations, including:



\- Dataset sizes: 10,000 to 1,000,000 points.

\- Dimensions: 2, 8, and 16.

\- Cluster counts: 2 and 4.

\- Parallel thresholds: 100 to 10,000.



The benchmark uses warm-up runs and repeated measurements, reporting median execution times and speedup.



Existing benchmark results are provided in `benchmark\_results.csv`.



To regenerate the benchmark results, compile the project and run:



```bash

java -cp out kmeans.KMeansBenchmark

```



This benchmark can take several minutes to complete.



## Output and Evaluation Metrics



The experiment runner reports:



\- Algorithm and initialization method.

\- Dataset size and dimensions.

\- Number of clusters.

\- Execution time.

\- Number of iterations.

\- Convergence status.

\- Sum of Squared Errors (SSE).

\- Empty-cluster updates.

\- Final centroids and cluster counts.



The benchmark CSV contains the measurements used to compare sequential and parallel performance.



## Bonus Features



### K-Means++ Initialization



An improved initialization strategy that selects initial centroids using distance-weighted probabilities. It uses the configured seed for reproducibility.



### Cluster Visualization



The visualization displays clustered data points, centroid markers, cluster labels, and summary information. For datasets with more than two dimensions, the first two dimensions are used for display.



## Notes



\- The project targets Java 17.

\- The `out/` directory contains compiled classes and is excluded from version control.

\- The benchmark results are provided in `benchmark\_results.csv`.

\- The example visualization is provided in `clusters.png`.





