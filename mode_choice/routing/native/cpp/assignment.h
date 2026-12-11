#pragma once
#include "graph.h"
#include "vdf.h"
#include <array>

namespace native_routing {
struct Path {
    std::vector<unsigned> arcs; // Excludes departure link; includes arrival link.
    bool reachable = false;
};

class Assignment {
    friend class RouteChoice;
protected:
    const Graph& g;
    const Demand& d;
    const Settings& s;
    CustomizableContractionHierarchy cch;
    CustomizableContractionHierarchyParallelization parallel;
    std::vector<double> flow, time, raw;
    std::vector<unsigned> metric_weights, turn_weights;
    std::ofstream routes, states, iterations;
    std::ifstream metadata;
    std::ifstream warm_state;
    std::ofstream saved_state;
    bool feedback;
    std::array<double,4> route_parameters;
    std::vector<double> preference_cost;
    size_t failures = 0;
    unsigned cached_class = invalid_id;
    uint64_t time_version = 0, cached_version = std::numeric_limits<uint64_t>::max();

    bool valid(size_t i) const {
        unsigned a = d.origin[i], b = d.destination[i], mask = 1u << d.cls[i];
        return a < g.tail.size() && b < g.tail.size() && (g.allowed[a] & mask) && (g.allowed[b] & mask)
               && g.capacity[a] > 0 && g.capacity[b] > 0;
    }
    double arc_time(unsigned a, unsigned cls) const {
        return cls ? std::max(time[a], g.length[a] / s.truck_max_speed) : time[a];
    }
    double arc_cost(unsigned a, unsigned cls) const {
        return arc_time(a, cls) + route_parameters[0] * g.length[a] / 10
               + (preference_cost.empty() ? 0. : preference_cost[a])
               + g.toll[a] * 3600 / s.tolls_value_of_time + g.border[a];
    }
    const std::vector<unsigned>& routing_weights() const { return g.edge_based ? turn_weights : metric_weights; }
    unsigned source(size_t trip) const { return g.edge_based ? d.origin[trip] : g.head[d.origin[trip]]; }
    unsigned target(size_t trip) const { return g.edge_based ? d.destination[trip] : g.tail[d.destination[trip]]; }
    void unpack(CustomizableContractionHierarchyQuery& query,size_t trip,Path& path) const {
        path.arcs=query.get_arc_path();
        if (g.edge_based) for (unsigned& edge:path.arcs) edge=g.turn_head[edge];
        else path.arcs.push_back(d.destination[trip]);
        path.reachable=true;
    }
    void customize(CustomizableContractionHierarchyMetric& metric, unsigned cls) {
        if (cached_class == cls && cached_version == time_version) return;
        #pragma omp parallel for num_threads(s.threads) schedule(static)
        for (size_t a=0; a<flow.size(); ++a) {
            double cost = arc_cost(a, cls) * 1000;
            metric_weights[a] = (!(g.allowed[a] & (1u << cls)) || g.capacity[a] <= 0 || cost >= inf_weight-1)
                                ? inf_weight : unsigned(std::max(1., std::round(cost)));
        }
        if (g.edge_based) {
            #pragma omp parallel for num_threads(s.threads) schedule(static)
            for (size_t e=0;e<turn_weights.size();++e)
                turn_weights[e]=(g.turn_allowed[e] & (1u<<cls)) ? metric_weights[g.turn_head[e]] : inf_weight;
        }
        metric.reset(routing_weights());
        parallel.customize(metric, s.threads);
        cached_class = cls;
        cached_version = time_version;
    }
    double path_cost(const Path& path, unsigned cls) const {
        double sum = 0;
        for (unsigned a : path.arcs) sum += arc_cost(a, cls);
        return sum;
    }
    double refresh() {
        double residual = 0, denominator = 0, maximum = 0;
        // Each link is independent; only the final diagnostic reduction is serial.
        #pragma omp parallel for num_threads(s.threads) schedule(static)
        for (size_t a=0; a<flow.size(); ++a) {
            double ratio = g.capacity[a] > 0 ? flow[a] / (s.sample_size * g.capacity[a]) : 0;
            raw[a] = bounded_bpr_time(g.free_time[a], g.length[a], ratio, s.bpr_alpha, s.bpr_beta, s.min_speed);
            time[a] = bounded_congestion_time(time[a] + s.smoothing * (raw[a] - time[a]),
                                               g.free_time[a], g.length[a], s.min_speed);
        }
        for (size_t a=0; a<flow.size(); ++a) {
            require(std::isfinite(raw[a]) && std::isfinite(time[a]), "BPR overflow: inspect capacities and demand weights");
            residual += flow[a] * std::abs(raw[a] - time[a]);
            denominator += flow[a] * std::max(time[a], 1e-9);
            maximum = std::max(maximum, std::abs(raw[a]-time[a])/std::max(time[a],1e-9));
        }
        ++time_version;
        return std::max(maximum, denominator > 0 ? residual / denominator : 0);
    }

    // Queries run in parallel; path changes are applied in input order. This
    // avoids atomics, thread-dependent floating sums and per-worker dense flows.
    size_t reroute(const std::vector<size_t>& ids, std::vector<Path>& paths,
                   CustomizableContractionHierarchyMetric& metric, unsigned iteration, bool probes=false, bool frozen=false) {
        size_t selected = 0;
        double fraction = iteration ? 1. / (iteration+1) : 1.;
        for (unsigned cls=0; cls<2; ++cls) {
            std::vector<size_t> picked;
            for (size_t j=0; j<ids.size(); ++j) {
                size_t i=ids[j];
                if (d.cls[i] != cls || !valid(i) || (!frozen && ((d.weight[i] == 0) != probes))) continue;
                if (!iteration || uniform(d.keys[i] ^ splitmix(s.seed) ^ splitmix(iteration)) < fraction) picked.push_back(j);
            }
            if (picked.empty()) continue;
            selected += picked.size();
            customize(metric, cls);
            std::vector<Path> replacements(picked.size());
            #pragma omp parallel num_threads(s.threads)
            {
                CustomizableContractionHierarchyQuery query(metric);
                #pragma omp for schedule(dynamic, 64)
                for (size_t k=0; k<picked.size(); ++k) {
                    size_t i = ids[picked[k]];
                    auto& path = replacements[k];
                    if (d.origin[i] == d.destination[i]) { path.reachable = true; continue; }
                    query.reset().add_source(source(i)).add_target(target(i)).run();
                    if (query.get_distance() == inf_weight || metric_weights[d.destination[i]] == inf_weight) continue;
                    unpack(query,i,path);
                }
            }
            for (size_t k=0; k<picked.size(); ++k) {
                size_t j = picked[k], i = ids[j];
                double w = d.weight[i] * d.pcu[i];
                if (!frozen) for (unsigned a : paths[j].arcs) flow[a] -= w;
                paths[j] = std::move(replacements[k]);
                if (!frozen) for (unsigned a : paths[j].arcs) flow[a] += w;
            }
        }
        for (double& value : flow) {
            require(value >= -1e-6, "Negative native assignment flow");
            if (value < 0) value = 0;
        }
        return selected;
    }

    double gap(const std::vector<size_t>& ids, const std::vector<Path>& paths,
               CustomizableContractionHierarchyMetric& metric, bool full) {
        std::vector<double> improvement(ids.size(), 0), cost(ids.size(), 0);
        for (unsigned cls=0; cls<2; ++cls) {
            std::vector<size_t> picked;
            for (size_t j=0; j<ids.size(); ++j) {
                size_t i=ids[j];
                if (d.cls[i] == cls && d.weight[i] > 0 && paths[j].reachable
                    && (full || uniform(d.keys[i] ^ splitmix(s.seed) ^ 0xa10bULL) < s.monitor_fraction)) picked.push_back(j);
            }
            if (picked.empty()) continue;
            customize(metric, cls);
            #pragma omp parallel num_threads(s.threads)
            {
                CustomizableContractionHierarchyQuery query(metric);
                #pragma omp for schedule(dynamic, 64)
                for (size_t j : picked) {
                    size_t i=ids[j];
                    double current=path_cost(paths[j], cls), best=0;
                    if (d.origin[i] != d.destination[i]) {
                        query.reset().add_source(source(i)).add_target(target(i)).run();
                        unsigned distance=query.get_distance();
                        if (distance == inf_weight) {
                            cost[j]=d.weight[i]*d.pcu[i]*std::max(current,1.);
                            improvement[j]=cost[j];
                            continue;
                        }
                        best=distance/1000. + (g.edge_based ? 0. : arc_cost(d.destination[i], cls));
                    }
                    double w=d.weight[i]*d.pcu[i];
                    improvement[j]=w*std::max(0., current-best);
                    cost[j]=w*current;
                }
            }
        }
        double numerator=0, denominator=0;
        for (size_t j=0; j<ids.size(); ++j) { numerator+=improvement[j]; denominator+=cost[j]; }
        return denominator > 0 ? numerator/denominator : 0;
    }

    void export_hour(unsigned hour, const std::vector<size_t>& ids, const std::vector<Path>& paths) {
        for (size_t j=0; j<ids.size(); ++j) {
            size_t i=ids[j];
            std::string prefix;
            require(bool(std::getline(metadata, prefix)), "Missing native request metadata");
            routes << prefix << ',';
            const Path& path=paths[j];
            if (!path.reachable) { routes << "NaN,NaN,,,,0\n"; ++failures; continue; }
            double duration=0, distance=0;
            for (unsigned a : path.arcs) { duration+=arc_time(a,d.cls[i]); distance+=g.length[a]; }
            std::vector<unsigned> sequence{d.origin[i]};
            sequence.insert(sequence.end(),path.arcs.begin(),path.arcs.end());
            std::ostringstream description, links, route;
            for (size_t k=0; k<sequence.size(); ++k) {
                if (k) { links << ','; description << ' '; }
                links << g.json_ids[sequence[k]]; description << g.ids[sequence[k]];
            }
            std::string mode=d.cls[i] ? "truck" : "car";
            // Zero-flow passengers use the car path; export retags them in Python.
            route << std::setprecision(17) << "{\"version\":1,\"mode\":" << json(mode)
                  << ",\"departureTime\":" << d.departure[i] << ",\"parts\":[{\"kind\":\"leg\",\"mode\":" << json(mode)
                  << ",\"routingMode\":null,\"departureTime\":" << d.departure[i] << ",\"travelTime\":" << duration
                  << ",\"route\":{\"type\":\"links\",\"startLink\":" << g.json_ids[d.origin[i]]
                  << ",\"endLink\":" << g.json_ids[d.destination[i]] << ",\"description\":" << json(description.str())
                  << ",\"distance\":" << distance << ",\"travelTime\":" << duration << ",\"links\":[" << links.str() << "]}}]}";
            routes << duration << ',' << distance << ',' << csv(route.str()) << ',' << csv(g.ids[d.origin[i]])
                   << ',' << csv(g.ids[d.destination[i]]) << ',' << sequence.size() << '\n';
        }
        for (size_t a=0; a<flow.size(); ++a) if (flow[a] > 0)
            states << hour << ',' << a << ',' << flow[a] << ',' << time[a] << ',' << raw[a] << '\n';
    }

public:
    Assignment(const Graph& graph, const Demand& demand, const Settings& settings,
               const std::string& input, const std::string& output, const std::string& state="", bool memory_only=false)
        : g(graph), d(demand), s(settings), cch(g.order,g.routing_tail(),g.routing_head()), parallel(cch),
          flow(g.tail.size(),0), time(g.free_time), raw(g.free_time), metric_weights(g.tail.size(),1),
          turn_weights(g.turn_tail.size(),1),
          feedback(memory_only || !state.empty()), route_parameters{{settings.distance_utility,0.,0.,0.}} {
        if (memory_only) return;
        routes.open(output+"/car_routes.csv"); states.open(output+"/link_states.csv");
        iterations.open(output+"/iterations.csv"); metadata.open(input+"/metadata.csv");
        saved_state.open(output+"/travel_times.bin",std::ios::binary);
        require(bool(routes) && bool(states) && bool(iterations) && bool(metadata), "Cannot open assignment input/output");
        require(bool(saved_state), "Cannot open hourly travel-time output");
        if (feedback) {
            warm_state.open(state,std::ios::binary);
            require(bool(warm_state), "Cannot open warm-start hourly travel times");
            warm_state.seekg(0,std::ios::end);
            require(warm_state.tellg()==std::streamoff(24*g.tail.size()*sizeof(double)), "Misaligned hourly travel-time state");
            warm_state.seekg(0);
            require(s.max_iterations==0, "Feedback refresh performs one assignment and one smoothed VDF update");
        }
        std::string header;
        require(bool(std::getline(metadata,header)), "Missing request metadata header");
        routes << std::setprecision(17) << header << ",travel_time,travel_distance,route,origin_link_id,destination_link_id,link_count\n";
        states << std::setprecision(17) << "hour,arc,flow_pcu,travel_time,bpr_travel_time\n";
        iterations << std::setprecision(17) << "hour,iteration,requested_fraction,routed_trips,routing_seconds,vdf_seconds,check_seconds,seconds,gap,time_change,bpr_residual,full_check,converged\n";
    }
    void run() {
        auto total_start=Clock::now();
        size_t cursor=0;
        for (unsigned hour=0; hour<24; ++hour) {
            std::vector<size_t> ids;
            while (cursor<d.origin.size() && d.hour[cursor]==hour) ids.push_back(cursor++);
            std::fill(flow.begin(),flow.end(),0); time=g.free_time; raw=g.free_time;
            if (feedback) {
                warm_state.read(reinterpret_cast<char*>(time.data()),time.size()*sizeof(double));
                require(bool(warm_state), "Truncated warm-start travel times");
                for (size_t a=0;a<time.size();++a) {
                    require(std::isfinite(time[a]) && time[a]>=g.free_time[a], "Invalid warm-start travel time");
                    time[a] = bounded_congestion_time(time[a], g.free_time[a], g.length[a], s.min_speed);
                }
            }
            if (ids.empty()) {
                if (feedback) refresh();
                saved_state.write(reinterpret_cast<const char*>(time.data()),time.size()*sizeof(double));
                continue;
            }
            cached_class=invalid_id;
            std::vector<Path> paths(ids.size());
            CustomizableContractionHierarchyMetric metric(cch,routing_weights());
            unsigned stable=0;
            bool converged=false;
            for (unsigned k=0; k<=s.max_iterations; ++k) {
                auto start=Clock::now();
                size_t count=reroute(ids,paths,metric,k);
                double routing_seconds=seconds(start);
                auto before=time;
                auto vdf_start=Clock::now();
                double residual=refresh();
                double change=0, denominator=0;
                for (size_t a=0;a<flow.size();++a) { change+=flow[a]*std::abs(time[a]-before[a]); denominator+=flow[a]*std::max(time[a],1e-9); }
                change=denominator>0 ? change/denominator : 0;
                double vdf_seconds=seconds(vdf_start);
                auto check_start=Clock::now();
                bool full=(!feedback && k==s.max_iterations);
                double error=feedback ? std::numeric_limits<double>::quiet_NaN() : gap(ids,paths,metric,full);
                bool small=error<=s.gap_tolerance && change<=s.time_tolerance && residual<=s.time_tolerance;
                stable=(k>0 && small) ? stable+1 : 0;
                if (stable>=2 && !full) { full=true; error=gap(ids,paths,metric,true); }
                converged=stable>=2 && full && error<=s.gap_tolerance;
                double check_seconds=seconds(check_start), duration=seconds(start);
                double fraction=k ? 1./(k+1) : 1.;
                iterations << hour << ',' << k << ',' << fraction << ',' << count << ',' << routing_seconds
                           << ',' << vdf_seconds << ',' << check_seconds << ',' << duration << ',' << error << ',' << change
                           << ',' << residual << ',' << full << ',' << converged << '\n';
                iterations.flush();
                std::cout << std::fixed << std::setprecision(3) << "Native CCH hour=" << hour << " iteration=" << k
                          << " reroute=" << fraction*100 << "% routed=" << count << " routing=" << routing_seconds
                          << "s vdf=" << vdf_seconds << "s check=" << check_seconds << "s elapsed=" << duration
                          << "s gap=" << error << " time_change=" << change << " bpr_residual=" << residual
                          << " full_check=" << full << " converged=" << converged << std::endl;
                if (converged) break;
            }
            // Passenger probes never affect congestion and are routed only once.
            auto final_start=Clock::now();
            size_t probes=reroute(ids,paths,metric,0,true,feedback);
            export_hour(hour,ids,paths);
            saved_state.write(reinterpret_cast<const char*>(time.data()),time.size()*sizeof(double));
            std::cout << "Native CCH hour=" << hour << (feedback ? " final_alternatives=" : " final_probes=")
                      << probes << " export=" << seconds(final_start)
                      << "s status=" << (feedback ? "network_refresh" : converged ? "converged" : "iteration_limit") << std::endl;
        }
        std::string extra;
        require(!std::getline(metadata,extra), "Extra native request metadata");
        require(bool(saved_state), "Failed to persist hourly travel-time state");
        std::cout << "Native CCH finished trips=" << d.origin.size() << " unroutable=" << failures
                  << " total=" << seconds(total_start) << "s" << std::endl;
    }
};
}
