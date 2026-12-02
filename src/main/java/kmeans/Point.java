package kmeans;

/**
 * One observation. A point is not a cluster and it is not a centroid: its
 * coordinates are the measured values and they do not move during K-Means.
 *
 * <p>The coordinates live in one object so every algorithm uses the same
 * dimension check, the same finite-value check, and the same squared
 * Euclidean distance. Callers cannot change a point by writing into the
 * array they passed to the constructor; that array is copied.
 */
public final class Point {

    private final double[] coordinates;

    /**
     * Copies {@code coordinates}. The copy is rejected when it is empty or
     * any value is NaN or infinite.
     */
    public Point(double[] coordinates) {
        if (coordinates == null) {
            throw new NullPointerException("coordinates must not be null");
        }
        if (coordinates.length == 0) {
            throw new IllegalArgumentException("points must have at least one dimension");
        }
        this.coordinates = new double[coordinates.length];
        for (int d = 0; d < coordinates.length; d++) {
            if (Double.isNaN(coordinates[d]) || Double.isInfinite(coordinates[d])) {
                throw new IllegalArgumentException(
                        "point coordinate " + d + " must be finite, got " + coordinates[d]);
            }
            this.coordinates[d] = coordinates[d];
        }
    }

    public int getDimensions() {
        return coordinates.length;
    }

    public double getCoordinate(int dimension) {
        if (dimension < 0 || dimension >= coordinates.length) {
            throw new IllegalArgumentException(
                    "dimension " + dimension + " is outside 0.." + (coordinates.length - 1));
        }
        return coordinates[dimension];
    }

    /** A new array. Changing it does not change this point. */
    public double[] copyCoordinates() {
        return coordinates.clone();
    }

    /**
     * Squared Euclidean distance. The square root is not required when only
     * the nearest centroid matters, because the square root keeps the same order.
     */
    public double squaredDistanceTo(Point other) {
        if (other == null) {
            throw new NullPointerException("point must not be null");
        }
        if (coordinates.length != other.coordinates.length) {
            throw new IllegalArgumentException(
                    "dimension mismatch: " + coordinates.length + " vs " + other.coordinates.length);
        }
        double sum = 0.0;
        for (int d = 0; d < coordinates.length; d++) {
            double delta = coordinates[d] - other.coordinates[d];
            sum += delta * delta;
        }
        return sum;
    }

    /**
     * Index of the nearest centroid. An equal distance keeps the smaller index,
     * so the same point always receives the same cluster.
     */
    public int nearestCentroid(Centroid[] centroids) {
        if (centroids == null || centroids.length == 0) {
            throw new IllegalArgumentException("centroids must contain at least one centroid");
        }
        int bestIndex = 0;
        double bestDistance = squaredDistanceTo(centroids[0].asPoint());
        for (int c = 1; c < centroids.length; c++) {
            double distance = squaredDistanceTo(centroids[c].asPoint());
            if (distance < bestDistance) {
                bestDistance = distance;
                bestIndex = c;
            }
        }
        return bestIndex;
    }
}
