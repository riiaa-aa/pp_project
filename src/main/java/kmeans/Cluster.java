package kmeans;

import java.util.ArrayList;
import java.util.List;

/**
 * Cluster {@code index} together with its current {@link Centroid}.
 *
 * <p>The points that belong to the cluster are not stored here. Membership is
 * the assignment array: point {@code i} belongs to this cluster when
 * {@code assignments[i] == index}. A parallel task can therefore add
 * coordinate sums without appending to a shared point list.
 */
public final class Cluster {

    private final int index;
    private final Centroid centroid;

    public Cluster(int index, Centroid centroid) {
        if (index < 0) {
            throw new IllegalArgumentException("cluster index must be >= 0, got " + index);
        }
        if (centroid == null) {
            throw new NullPointerException("centroid must not be null");
        }
        this.index = index;
        this.centroid = centroid;
    }

    public int getIndex() {
        return index;
    }

    public Centroid getCentroid() {
        return centroid;
    }

    /**
     * Points currently labeled with this cluster's index, in dataset order.
     * The returned list is a new list; changing it does not change the dataset.
     */
    public List<Point> members(Point[] data, int[] assignments) {
        requireAligned(data, assignments);
        List<Point> members = new ArrayList<Point>();
        for (int i = 0; i < data.length; i++) {
            if (assignments[i] == index) {
                Point point = data[i];
                if (point == null) {
                    throw new NullPointerException("point " + i + " must not be null");
                }
                members.add(point);
            }
        }
        return members;
    }

    /**
     * Mean of the points assigned to this cluster.
     *
     * <p>When the count is zero the previous centroid is kept and the movement
     * is zero. The mean is never computed by dividing by zero.
     */
    public Recalculation recalculate(Point[] data, int[] assignments) {
        requireAligned(data, assignments);
        int dimensions = centroid.getDimensions();
        double[] sum = new double[dimensions];
        int count = 0;
        for (int i = 0; i < data.length; i++) {
            if (assignments[i] != index) {
                continue;
            }
            Point point = data[i];
            if (point == null) {
                throw new NullPointerException("point " + i + " must not be null");
            }
            if (point.getDimensions() != dimensions) {
                throw new IllegalArgumentException(
                        "point " + i + " has dimension " + point.getDimensions()
                                + " but expected " + dimensions);
            }
            count++;
            for (int d = 0; d < dimensions; d++) {
                sum[d] += point.getCoordinate(d);
            }
        }
        return recalculateFromSums(sum, count);
    }

    /**
     * Updates this cluster from pre-accumulated coordinate sums and point count.
     *
     * <p>When {@code count} is zero, the previous centroid is kept with zero movement.
     */
    public Recalculation recalculateFromSums(double[] sums, int count) {
        int dimensions = centroid.getDimensions();
        if (sums == null) {
            throw new NullPointerException("sums must not be null");
        }
        if (sums.length != dimensions) {
            throw new IllegalArgumentException(
                    "sums length " + sums.length + " does not match centroid dimensions "
                            + dimensions);
        }
        return recalculateFromSumsSlice(sums, 0, count);
    }

    /**
     * Package-private variant consuming a contiguous {@code dimensions}-length
     * slice starting at {@code offset} inside a flat per-cluster sums array.
     */
    Recalculation recalculateFromSumsSlice(double[] sums, int offset, int count) {
        int dimensions = centroid.getDimensions();
        if (sums == null) {
            throw new NullPointerException("sums must not be null");
        }
        if (offset < 0 || offset + dimensions > sums.length) {
            throw new IllegalArgumentException(
                    "sums slice [" + offset + ".." + (offset + dimensions)
                            + ") out of bounds for length " + sums.length);
        }
        if (count < 0) {
            throw new IllegalArgumentException("count must be >= 0, got " + count);
        }
        for (int d = 0; d < dimensions; d++) {
            double value = sums[offset + d];
            if (Double.isNaN(value) || Double.isInfinite(value)) {
                throw new IllegalArgumentException(
                        "sum coordinate " + d + " must be finite, got " + value);
            }
        }
        if (count == 0) {
            return new Recalculation(this, 0.0, true, 0);
        }
        double[] mean = new double[dimensions];
        for (int d = 0; d < dimensions; d++) {
            mean[d] = sums[offset + d] / count;
        }
        Centroid updated = new Centroid(mean);
        double movement = centroid.euclideanDistanceTo(updated);
        return new Recalculation(new Cluster(index, updated), movement, false, count);
    }

    private void requireAligned(Point[] data, int[] assignments) {
        if (data == null) {
            throw new NullPointerException("dataset must not be null");
        }
        if (assignments == null) {
            throw new NullPointerException("assignments must not be null");
        }
        if (data.length != assignments.length) {
            throw new IllegalArgumentException(
                    "assignments length " + assignments.length
                            + " does not match the number of points " + data.length);
        }
    }

    /**
     * Result of one cluster update: the cluster to keep, how far its centroid
     * moved, and whether the empty-cluster rule was used.
     */
    public static final class Recalculation {
        private final Cluster cluster;
        private final double movement;
        private final boolean empty;
        private final int count;

        Recalculation(Cluster cluster, double movement, boolean empty, int count) {
            this.cluster = cluster;
            this.movement = movement;
            this.empty = empty;
            this.count = count;
        }

        public Cluster getCluster() {
            return cluster;
        }

        public Centroid getCentroid() {
            return cluster.getCentroid();
        }

        public double getMovement() {
            return movement;
        }

        public boolean isEmpty() {
            return empty;
        }

        public int getCount() {
            return count;
        }
    }
}
