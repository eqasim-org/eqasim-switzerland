#pragma once
#include <algorithm>
#include <cmath>

namespace native_routing {
// Congestion never accelerates links whose free-flow speed is below the floor.
inline double congestion_time_limit(double free_time, double length, double min_speed) {
    return std::max(free_time, length / min_speed);
}

inline double bounded_congestion_time(double value, double free_time, double length, double min_speed) {
    return std::max(free_time, std::min(value, congestion_time_limit(free_time, length, min_speed)));
}

inline double bounded_bpr_time(double free_time, double length, double ratio,
                               double alpha, double beta, double min_speed) {
    if (free_time == 0 || alpha == 0 || ratio <= 0) return free_time;
    // Positive pow overflow is harmless here: saturated costs use the finite cap.
    const double candidate = free_time * (1 + alpha * std::pow(ratio, beta));
    return std::min(candidate, congestion_time_limit(free_time, length, min_speed));
}
}
