#pragma once
#include <routingkit/customizable_contraction_hierarchy.h>
#include <routingkit/nested_dissection.h>
#include <routingkit/vector_io.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace native_routing {
using namespace RoutingKit;
using Clock = std::chrono::steady_clock;
inline double seconds(Clock::time_point start) { return std::chrono::duration<double>(Clock::now()-start).count(); }
inline void require(bool ok, const std::string& message) { if (!ok) throw std::runtime_error(message); }

inline std::string json(const std::string& value) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << unsigned(c) << std::dec;
        else out << c;
    }
    out << '"';
    return out.str();
}
inline std::string csv(const std::string& value) {
    std::string result = "\"";
    for (char c : value) { if (c == '"') result += '"'; result += c; }
    return result + '"';
}
inline uint64_t splitmix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
inline double uniform(uint64_t key) { return (splitmix(key) >> 11) * 0x1.0p-53; }

struct Settings {
    unsigned threads, max_iterations;
    uint64_t seed;
    double sample_size, bpr_alpha, bpr_beta, smoothing, min_speed;
    double gap_tolerance, time_tolerance, monitor_fraction;
    double truck_max_speed, distance_utility, tolls_value_of_time;
    explicit Settings(const std::string& path) {
        std::ifstream in(path);
        require(bool(in), "Cannot open native settings");
        std::map<std::string, std::string> v;
        std::string key, value;
        while (in >> key >> value) v[key] = value;
        auto number = [&](const std::string& key) { require(v.count(key), "Missing native setting: "+key); return std::stod(v.at(key)); };
        double nt=number("threads"), ni=number("max_iterations");
        require(nt>=1 && nt<=std::numeric_limits<int>::max() && std::floor(nt)==nt
                && ni>=0 && ni<=std::numeric_limits<unsigned>::max() && std::floor(ni)==ni, "Invalid native iteration/thread count");
        threads=unsigned(nt); max_iterations=unsigned(ni);
        require(v.count("seed") && v.at("seed")[0]!='-', "Invalid native seed");
        seed=std::stoull(v.at("seed"));
        sample_size=number("sample_size");
        bpr_alpha=number("bpr_alpha"); bpr_beta=number("bpr_beta"); min_speed=number("min_speed");
        smoothing=number("smoothing");
        gap_tolerance=number("gap_tolerance"); time_tolerance=number("time_tolerance");
        monitor_fraction=number("monitor_fraction");
        truck_max_speed=number("truck_max_speed");
        distance_utility=number("distance_utility");
        tolls_value_of_time=number("tolls_value_of_time");
        require(threads > 0 && threads <= unsigned(std::numeric_limits<int>::max()), "Invalid native threads");
        for (double x : {sample_size, bpr_beta, smoothing, min_speed, gap_tolerance,
                         time_tolerance, monitor_fraction, truck_max_speed, tolls_value_of_time})
            require(std::isfinite(x) && x > 0, "Invalid positive native setting");
        require(sample_size <= 1 && smoothing <= 1 && monitor_fraction <= 1
                && std::isfinite(distance_utility) && distance_utility >= 0
                && std::isfinite(bpr_alpha) && bpr_alpha >= 0, "Invalid native setting range");
    }
};

struct Graph {
    std::vector<unsigned> tail, head, order;
    std::vector<unsigned char> allowed;
    bool edge_based=false;
    std::vector<unsigned> turn_tail, turn_head;
    std::vector<unsigned char> turn_allowed;
    std::vector<double> length, free_time, capacity, toll, border;
    std::vector<std::string> ids, json_ids;
    explicit Graph(const std::string& directory, bool prepared=true) {
        tail = load_vector<unsigned>(directory + "/tail.bin"); head = load_vector<unsigned>(directory + "/head.bin");
        allowed = load_vector<unsigned char>(directory + "/allowed.bin");
        length = load_vector<double>(directory + "/length.bin"); free_time = load_vector<double>(directory + "/free_time.bin");
        capacity = load_vector<double>(directory + "/capacity.bin"); toll = load_vector<double>(directory + "/toll.bin");
        border = load_vector<double>(directory + "/border.bin");
        for (size_t size : {head.size(), allowed.size(), length.size(), free_time.size(), capacity.size(), toll.size(), border.size()})
            require(size == tail.size(), "Misaligned native graph arrays");
        require(!tail.empty(), "Empty native road graph");
        edge_based=bool(std::ifstream(directory+"/turn_from.bin",std::ios::binary));
        for (size_t a=0; a<tail.size(); ++a) {
            require(std::isfinite(length[a]) && length[a] >= 0 && std::isfinite(free_time[a]) && free_time[a] >= 0
                    && std::isfinite(capacity[a]) && capacity[a] >= 0 && std::isfinite(toll[a]) && toll[a] >= 0
                    && std::isfinite(border[a]) && border[a] >= 0 && allowed[a] > 0 && allowed[a] <= 3,
                    "Invalid native graph value");
        }
        if (prepared) {
            order = load_vector<unsigned>(directory + "/order.bin");
            if (edge_based) {
                turn_tail=load_vector<unsigned>(directory+"/routing_tail.bin");
                turn_head=load_vector<unsigned>(directory+"/routing_head.bin");
                turn_allowed=load_vector<unsigned char>(directory+"/routing_allowed.bin");
                require(order.size()==tail.size() && turn_head.size()==turn_tail.size()
                        && turn_allowed.size()==turn_tail.size(),"Misaligned turn-aware topology");
                for (size_t e=0;e<turn_tail.size();++e) {
                    unsigned a=turn_tail[e],b=turn_head[e],mask=turn_allowed[e];
                    require(a<tail.size() && b<tail.size() && head[a]==tail[b] && mask>0
                            && (mask & allowed[a] & allowed[b])==mask,"Invalid turn transition");
                }
            } else for (size_t a=0; a<tail.size(); ++a)
                require(tail[a] < order.size() && head[a] < order.size(), "Invalid graph node");
            std::ifstream in(directory + "/link_ids.txt");
            std::string line;
            while (std::getline(in, line)) { ids.push_back(line); json_ids.push_back(json(line)); }
            require(ids.size() == tail.size(), "Misaligned native link IDs");
        }
    }
    const std::vector<unsigned>& routing_tail() const { return edge_based ? turn_tail : tail; }
    const std::vector<unsigned>& routing_head() const { return edge_based ? turn_head : head; }
};

struct Demand {
    std::vector<unsigned> origin, destination;
    std::vector<unsigned char> hour, cls;
    std::vector<double> weight, pcu, departure;
    std::vector<uint64_t> keys;
    explicit Demand(const std::string& directory) {
        origin = load_vector<unsigned>(directory + "/origin_arc.bin"); destination = load_vector<unsigned>(directory + "/destination_arc.bin");
        hour = load_vector<unsigned char>(directory + "/hour.bin"); cls = load_vector<unsigned char>(directory + "/vehicle_class.bin");
        weight = load_vector<double>(directory + "/weight.bin"); pcu = load_vector<double>(directory + "/pcu.bin");
        departure = load_vector<double>(directory + "/departure_time.bin"); keys = load_vector<uint64_t>(directory + "/keys.bin");
        for (size_t size : {destination.size(), hour.size(), cls.size(), weight.size(), pcu.size(), departure.size(), keys.size()})
            require(size == origin.size(), "Misaligned native trip arrays");
        for (size_t i=0; i<origin.size(); ++i) {
            require(hour[i] < 24 && cls[i] < 2 && (i == 0 || hour[i] >= hour[i-1]), "Native trips must be sorted by valid hour");
            require(std::isfinite(weight[i]) && weight[i] >= 0 && std::isfinite(pcu[i]) && pcu[i] > 0
                    && std::isfinite(departure[i]) && departure[i] >= 0, "Invalid native trip weight/departure");
        }
    }
};
}
