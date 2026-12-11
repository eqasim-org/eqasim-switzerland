import com.graphhopper.GHRequest;
import com.graphhopper.GraphHopper;
import com.graphhopper.GraphHopperConfig;
import com.graphhopper.config.CHProfile;
import com.graphhopper.config.Profile;
import com.graphhopper.util.CustomModel;
import com.graphhopper.util.DistanceCalcEarth;
import com.graphhopper.util.GHUtility;
import com.graphhopper.util.exceptions.ConnectionNotFoundException;
import com.graphhopper.util.exceptions.PointNotFoundException;
import com.graphhopper.util.exceptions.PointOutOfBoundsException;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ForkJoinPool;
import java.util.stream.IntStream;

public class GraphHopperBatch {
    private static final List<String> PROFILES = List.of("foot", "bike");
    private static final int COORDINATE_BYTES = 4 * Double.BYTES;

    public static void main(String[] args) throws IOException {
        boolean build = args[0].equals("build");
        boolean elevation = build ? args.length > 4 : Boolean.parseBoolean(args[8]);
        int threads = Integer.parseInt(args[2]);
        if (threads < 1) {
            throw new IllegalArgumentException("Expected at least one worker");
        }
        var config = new GraphHopperConfig()
                .putObject("graph.location", args[1])
                .putObject("graph.dataaccess.default_type", "MMAP")
                .putObject("import.osm.ignored_highways", "")
                .putObject("graph.encoded_values", "foot_access, hike_rating, foot_priority, country, road_class, " +
                        "foot_road_access, mtb_rating, foot_average_speed, bike_priority, bike_road_access, " +
                        "bike_access, bike_average_speed" + (elevation ? ", average_slope, road_environment" : ""))
                .putObject("datareader.instructions", false)
                .putObject("datareader.worker_threads", threads)
                .putObject("prepare.subnetworks.threads", Math.min(threads, PROFILES.size()))
                .putObject("prepare.ch.threads", Math.min(threads, PROFILES.size()));
        config.setProfiles(PROFILES.stream().map(name -> profile(name, elevation)).toList());
        config.setCHProfiles(PROFILES.stream().map(CHProfile::new).toList());

        if (build) {
            config.putObject("datareader.file", args[3]);
            if (elevation) {
                config.putObject("graph.elevation.provider", "hgt")
                        .putObject("graph.elevation.cache_dir", args[4])
                        .putObject("graph.elevation.interpolate", "bilinear");
            }
        }
        var hopper = new GraphHopper().init(config).setElevation(elevation).setAllowWrites(build);
        try {
            if (build) {
                hopper.importOrLoad();
            } else {
                if (!hopper.load()) {
                    throw new IllegalStateException("GraphHopper graph does not exist: " + args[1]);
                }
            }
            if (!hopper.getCHGraphs().keySet().containsAll(PROFILES)) {
                throw new IllegalStateException("Expected CH graphs for walking and cycling");
            }
            if (!build) {
                double[] endpointSpeeds = Arrays.stream(args).skip(11).mapToDouble(Double::parseDouble).toArray();
                var elapsedNanos = route(hopper, args[3], Path.of(args[4]), Path.of(args[5]), threads,
                        Integer.parseInt(args[6]), Double.parseDouble(args[7]),
                        args.length > 9 && Boolean.parseBoolean(args[9]), endpointSpeeds);
                if (args.length > 10 && !args[10].isEmpty()) {
                    try (var times = new DataOutputStream(Files.newOutputStream(Path.of(args[10])))) {
                        for (long nanos : elapsedNanos) {
                            times.writeDouble(nanos / 1e9);
                        }
                    }
                }
            }
        } finally {
            hopper.close();
        }
    }

    private static Profile profile(String name, boolean elevation) {
        var model = GHUtility.loadCustomModelFromJar(name + ".json");
        if (elevation) {
            model = CustomModel.merge(model, GHUtility.loadCustomModelFromJar(name + "_elevation.json"));
        }
        return new Profile(name).setCustomModel(model);
    }

    private static long[] route(GraphHopper hopper, String profile, Path input, Path output,
                                int threads, int batchSize, double snapRadius, boolean masked,
                                double[] endpointSpeeds) throws IOException {
        // A request contains four big-endian doubles and, when masked, one byte of profile bits.
        // The response contains two doubles per profile per request, in input order.
        int recordBytes = COORDINATE_BYTES + (masked ? 1 : 0);
        List<String> profiles = profile.equals("both") ? PROFILES : List.of(profile);
        int profilesCount = profiles.size();
        if (endpointSpeeds.length != 0 && (endpointSpeeds.length != profilesCount ||
                Arrays.stream(endpointSpeeds).anyMatch(speed -> !Double.isFinite(speed) || speed <= 0))) {
            throw new IllegalArgumentException("Expected one positive finite endpoint speed per profile");
        }
        long[] elapsedNanos = new long[profilesCount];
        byte[] inputBatch = new byte[Math.multiplyExact(batchSize, recordBytes)];
        try (var pool = new ForkJoinPool(Math.min(threads, batchSize));
             var in = new BufferedInputStream(Files.newInputStream(input));
             var out = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(output)))) {
            int bytes;
            while ((bytes = in.readNBytes(inputBatch, 0, inputBatch.length)) > 0) {
                if (bytes % recordBytes != 0) {
                    throw new IOException("Incomplete GraphHopper request record");
                }
                var coordinates = ByteBuffer.wrap(inputBatch);
                int pairs = bytes / recordBytes;
                var results = new double[pairs * profilesCount * 2];
                Arrays.fill(results, Double.NaN);
                for (int i = 0; i < profilesCount; i++) {
                    int profileIndex = i;
                    String profileName = profiles.get(i);
                    double endpointSpeed = endpointSpeeds.length == 0 ? 0 : endpointSpeeds[i];
                    long started = System.nanoTime();
                    pool.submit(() -> IntStream.range(0, pairs).parallel().forEach(pair -> {
                        int start = pair * recordBytes;
                        if (!masked || (coordinates.get(start + COORDINATE_BYTES) & (1 << profileIndex)) != 0) {
                            int result = 2 * (pair * profilesCount + profileIndex);
                            routePair(hopper, profileName, coordinates, start, snapRadius, endpointSpeed,
                                    results, result);
                        }
                    })).join();
                    elapsedNanos[i] += System.nanoTime() - started;
                }
                for (double value : results) {
                    out.writeDouble(value);
                }
            }
        }
        return elapsedNanos;
    }

    private static void routePair(GraphHopper hopper, String profile, ByteBuffer coordinates,
                                  int start, double snapRadius, double endpointSpeed, double[] results, int output) {
        double originLon = coordinates.getDouble(start);
        double originLat = coordinates.getDouble(start + Double.BYTES);
        double destinationLon = coordinates.getDouble(start + 2 * Double.BYTES);
        double destinationLat = coordinates.getDouble(start + 3 * Double.BYTES);

        var request = new GHRequest(originLat, originLon, destinationLat, destinationLon).setProfile(profile)
                .putHint("instructions", false).putHint("calc_points", false);
        var response = hopper.route(request);
        if (response.hasErrors()) {
            for (var error : response.getErrors()) {
                if (!(error instanceof ConnectionNotFoundException ||
                        error instanceof PointNotFoundException || error instanceof PointOutOfBoundsException)) {
                    throw new IllegalStateException("GraphHopper route failed", error);
                }
            }
            return;
        }

        var path = response.getBest();
        var snapped = path.getWaypoints();
        var distance = DistanceCalcEarth.DIST_EARTH;
        double accessMeters = distance.calcDist(originLat, originLon, snapped.getLat(0), snapped.getLon(0));
        double egressMeters = distance.calcDist(destinationLat, destinationLon, snapped.getLat(1), snapped.getLon(1));
        if (accessMeters <= snapRadius && egressMeters <= snapRadius) {
            double endpointMeters = endpointSpeed > 0 ? accessMeters + egressMeters : 0;
            double endpointMinutes = endpointSpeed > 0 ? endpointMeters / endpointSpeed / 60.0 : 0;
            results[output] = (path.getDistance() + endpointMeters) / 1000.0;
            results[output + 1] = path.getTime() / 60000.0 + endpointMinutes;
        }
    }
}
