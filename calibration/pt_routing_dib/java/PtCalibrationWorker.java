// Compiled against the JAR selected by matsim.runtime.eqasim, never a separate runtime.
package org.eqasim.switzerland.ch_cmdp.rustRouting;

import ch.sbb.matsim.config.SwissRailRaptorConfigGroup;
import ch.sbb.matsim.routing.pt.raptor.*;
import com.fasterxml.jackson.databind.*;
import org.eqasim.core.components.raptor.*;
import org.matsim.api.core.v01.*;
import org.matsim.api.core.v01.population.*;
import org.matsim.core.config.*;
import org.matsim.core.network.io.MatsimNetworkReader;
import org.matsim.core.router.DefaultRoutingRequest;
import org.matsim.core.scenario.ScenarioUtils;
import org.matsim.facilities.*;
import org.matsim.pt.routes.TransitPassengerRoute;
import org.matsim.pt.transitSchedule.api.*;
import org.matsim.vehicles.MatsimVehicleReader;
import java.io.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;

public final class PtCalibrationWorker {
    private static final ObjectMapper JSON = new ObjectMapper();

    public static void main(String[] args) throws Exception {
        Path root = Path.of(args[1]);
        var config = ConfigUtils.loadConfig(args[0], new SwissRailRaptorConfigGroup(),
                new EqasimRaptorConfigGroup(), new RustRoutingConfigGroup());
        var scenario = ScenarioUtils.createScenario(config);
        new MatsimNetworkReader(scenario.getNetwork()).readFile(config.network().getInputFile());
        new TransitScheduleReader(scenario).readFile(config.transit().getTransitScheduleFile());
        if (config.transit().getVehiclesFile() != null)
            new MatsimVehicleReader(scenario.getTransitVehicles()).readFile(config.transit().getVehiclesFile());
        var raptorConfig = ConfigUtils.addOrGetModule(config, SwissRailRaptorConfigGroup.class);
        if (raptorConfig.isUseRangeQuery() || raptorConfig.isUseIntermodalAccessEgress()
                || raptorConfig.isUseCapacityConstraints() || raptorConfig.isUseModeMappingForPassengers())
            throw new IllegalArgumentException("Calibration requires static walking-access single-departure PT routing");
        if (raptorConfig.getTransferPenaltyCostPerTravelTimeHour() != 0.)
            throw new IllegalArgumentException("Calibration uses additive mode-pair penalties, without a travel-time slope");
        if (!"EPSG:2056".equals(config.global().getCoordinateSystem()))
            throw new IllegalArgumentException("Survey coordinates require EPSG:2056");
        var snapshot = new RustTimetableSnapshot(scenario);
        snapshot.write(root.resolve("timetable.bin"));
        export(snapshot, root);
        if (args[2].equals("export")) return;
        int threads = Integer.parseInt(args[3]);
        var data = SwissRailRaptorData.create(scenario.getTransitSchedule(), scenario.getTransitVehicles(),
                RaptorUtils.createStaticConfig(config), scenario.getNetwork(), new OccupancyData());
        JsonNode requests = JSON.readTree(root.resolve("requests.json").toFile());
        var pool = Executors.newFixedThreadPool(threads);
        write(root.resolve("ready.json"), Map.of("backend", "java", "requests", requests.size()));
        try (var input = new BufferedReader(new InputStreamReader(System.in))) {
            String line;
            while ((line = input.readLine()) != null) {
                var command = JSON.readTree(line);
                Path output = Path.of(command.get("output").asText());
                try {
                    var p = command.get("parameters");
                    var utilities = new EqasimRaptorConfigGroup();
                    utilities.travelTimeRail_u_h = -1.;
                    utilities.travelTimeBus_u_h = -p.get("bus").asDouble();
                    utilities.travelTimeTram_u_h = utilities.travelTimeSubway_u_h = -p.get("tram").asDouble();
                    utilities.travelTimeOther_u_h = -p.get("other").asDouble();
                    utilities.walkTime_u_h = -p.get("walk").asDouble();
                    utilities.waitTime_u_h = -p.get("wait").asDouble();
                    utilities.perTransfer_u = 0.;
                    var parameters = EqasimRaptorUtils.createParameters(config, utilities, scenario.getTransitSchedule(), false);
                    var workers = ThreadLocal.withInitial(() -> new SwissRailRaptor.Builder(data, config)
                        .with(person -> parameters)
                        .with(new ModeSpecificTransferCostCalculator((from, to, ignored) -> p.get(
                            from.equals("rail") && to.equals("rail") ? "transfer_rail" :
                            from.equals("rail") || to.equals("rail") ? "transfer_intermodal" : "transfer_other").asDouble()))
                        .build());
                    List<Callable<Map<String,Object>>> tasks = new ArrayList<>();
                    for (var request : requests) tasks.add(() -> {
                        var factory = scenario.getActivityFacilities().getFactory();
                        var from = factory.createActivityFacility(Id.create("from", ActivityFacility.class),
                            new Coord(request.get("origin_x").asDouble(), request.get("origin_y").asDouble()));
                        var to = factory.createActivityFacility(Id.create("to", ActivityFacility.class),
                            new Coord(request.get("destination_x").asDouble(), request.get("destination_y").asDouble()));
                        double departure = request.get("departure_time").asDouble();
                        var legs = workers.get().calcRoute(DefaultRoutingRequest.withoutAttributes(from, to, departure, null));
                        return metrics(request.get("request_index").asInt(), legs, scenario.getTransitSchedule(), departure);
                    });
                    List<Map<String,Object>> results = new ArrayList<>();
                    for (var future : pool.invokeAll(tasks)) results.add(future.get());
                    write(output, Map.of("results", results));
                } catch (Exception error) {
                    error.printStackTrace();
                    write(output, Map.of("error", error.toString()));
                }
            }
        } finally { pool.shutdownNow(); }
    }

    private static void export(RustTimetableSnapshot snapshot, Path root) throws Exception {
        var params = snapshot.parameters;
        var settings = ConfigUtils.addOrGetModule(snapshot.scenario.getConfig(), RustRoutingConfigGroup.class);
        Map<String,Object> metadata = new LinkedHashMap<>();
        metadata.put("access", snapshot.stopAccessSeconds);
        metadata.put("egress", snapshot.stopEgressSeconds);
        metadata.put("radius", params.getSearchRadius());
        metadata.put("extension", params.getExtensionRadius());
        metadata.put("speed", params.getBeelineWalkSpeed());
        metadata.put("direct_factor", params.getDirectWalkFactor());
        metadata.put("walk_factor", snapshot.walking.getBeelineWalkDistanceFactor());
        metadata.put("transfer_walk_margin", snapshot.walking.getTransferWalkMargin());
        metadata.put("transfer_min", Math.max(0., params.getTransferPenaltyMinimum()));
        metadata.put("transfer_max", Double.isFinite(params.getTransferPenaltyMaximum()) ? params.getTransferPenaltyMaximum() : null);
        metadata.put("max_boardings", settings.maxBoardings);
        metadata.put("max_duration", settings.maxDurationSeconds);
        metadata.put("search", Map.of("network_partition", settings.networkPartition,
            "transfer_blocks", settings.transferBlocks, "local_bound_settlements", settings.localBoundSettlements));
        metadata.put("policy", Map.of("work_budget", 0, "quality_wait_seconds", settings.qualityWaitSeconds,
            "quality_journey_seconds", settings.qualityJourneySeconds, "quality_radius_m", settings.qualityRadiusMeters));
        List<Object> trips = new ArrayList<>(), profiles = new ArrayList<>();
        var profileIds = new IdentityHashMap<TransitRoute,Integer>();
        for (var trip : snapshot.trips) {
            var profile = trip.profile();
            var route = profile.route();
            Integer index = profileIds.get(route);
            if (index == null) {
                index = profiles.size();
                profileIds.put(route, index);
                profiles.add(Map.of("stops", route.getStops().stream().map(s -> snapshot.indices.get(s.getStopFacility().getId())).toList(),
                    "arrivals", route.getStops().stream().map(s -> s.getArrivalOffset().orElse(s.getDepartureOffset().orElse(0))).toList(),
                    "departures", route.getStops().stream().map(s -> s.getDepartureOffset().orElse(s.getArrivalOffset().orElse(0))).toList(),
                    "distances", profile.distances()));
            }
            trips.add(Map.of("profile", index, "departure", trip.departure()));
        }
        metadata.put("profiles", profiles);
        metadata.put("trips", trips);
        write(root.resolve("metadata.json"), metadata);
    }

    private static Map<String,Object> metrics(int index, List<? extends PlanElement> elements,
            TransitSchedule schedule, double departure) {
        Map<String,Object> m = new LinkedHashMap<>();
        m.put("request_index", index);
        for (String name : List.of("route_distance_m", "access_distance_m", "egress_distance_m", "walk_time_s", "wait_time_s",
                "transfers", "rail_transfers", "intermodal_transfers", "other_transfers", "total_time_s",
                "used_rail", "used_bus", "used_tram", "used_other")) m.put(name, 0.);
        List<Leg> legs = elements == null ? List.of() : elements.stream().filter(e -> e instanceof Leg).map(e -> (Leg)e).toList();
        String previous = null;
        int boardings = 0;
        for (int i=0; i<legs.size(); i++) {
            var leg = legs.get(i);
            add(m, "route_distance_m", leg.getRoute().getDistance());
            if (leg.getRoute() instanceof TransitPassengerRoute route) {
                String mode = schedule.getTransitLines().get(route.getLineId()).getRoutes().get(route.getRouteId()).getTransportMode();
                m.put("used_" + (Set.of("rail", "bus", "tram").contains(mode) ? mode : mode.equals("subway") ? "tram" : "other"), 1.);
                add(m, "wait_time_s", route.getBoardingTime().seconds()-leg.getDepartureTime().seconds());
                if (previous != null) {
                    add(m, "transfers", 1.);
                    add(m, previous.equals("rail") && mode.equals("rail") ? "rail_transfers" :
                        previous.equals("rail") || mode.equals("rail") ? "intermodal_transfers" : "other_transfers", 1.);
                }
                previous = mode;
                boardings++;
            } else {
                add(m, "walk_time_s", leg.getTravelTime().seconds());
                if (i==0) m.put("access_distance_m", leg.getRoute().getDistance());
                if (i==legs.size()-1) m.put("egress_distance_m", leg.getRoute().getDistance());
            }
        }
        m.put("success", boardings>0);
        if (!legs.isEmpty()) {
            var last = legs.getLast();
            m.put("total_time_s", last.getDepartureTime().seconds()+last.getTravelTime().seconds()-departure);
        }
        return m;
    }

    private static void add(Map<String,Object> m, String key, double value) {
        m.put(key, ((Number)m.get(key)).doubleValue()+value);
    }
    private static void write(Path path, Object value) throws Exception {
        Path temporary = path.resolveSibling(path.getFileName()+".tmp");
        JSON.writeValue(temporary.toFile(), value);
        Files.move(temporary, path, StandardCopyOption.REPLACE_EXISTING);
    }
}
