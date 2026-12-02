package kmeans;

/**
 * The center of a cluster. A centroid has coordinates, like a {@link Point},
 * but those coordinates are a computed mean (or a chosen starting row), not
 * an original observation. K-Means replaces centroids; it does not move the
 * data points.
 *
 * <p>Instances are immutable. An update returns a new centroid, which lets a
 * parallel implementation publish a finished center without writing into a
 * center another task is still reading.
 */
public final class Centroid {

    private final Point location;

    public Centroid(double[] coordinates) {
        this.location = new Point(coordinates);
    }

    public static Centroid fromPoint(Point point) {
        if (point == null) {
            throw new NullPointerException("point must not be null");
        }
        return new Centroid(point.copyCoordinates());
    }

    public int getDimensions() {
        return location.getDimensions();
    }

    public double getCoordinate(int dimension) {
        return location.getCoordinate(dimension);
    }

    public double[] copyCoordinates() {
        return location.copyCoordinates();
    }

    /** The same numbers wrapped as a point, so distance has one implementation. */
    public Point asPoint() {
        return location;
    }

    /** Ordinary Euclidean distance, used for the convergence tolerance. */
    public double euclideanDistanceTo(Centroid other) {
        if (other == null) {
            throw new NullPointerException("centroid must not be null");
        }
        return Math.sqrt(location.squaredDistanceTo(other.location));
    }
}
