// Exact logit marginals and covariance products; one reusable workspace per worker.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include <omp.h>

namespace {
constexpr double negative_infinity = -std::numeric_limits<double>::infinity();
struct Workspace {
    std::vector<double> alpha, forward_reward, beta, previous, reward, previous_reward, maximum, sum;
    Workspace(size_t states, size_t width) : alpha(states), forward_reward(states), beta(width), previous(width),
        reward(width), previous_reward(width), maximum(width), sum(width) {}
};
}

extern "C" int tour_moments(int64_t count, int64_t trips, int64_t modes,
    const double* utilities, const double* rewards, double* probabilities, double* derivatives,
    const int64_t* edge_offsets, const int64_t* state_offsets, const int64_t* sources,
    const int64_t* targets, const int64_t* edge_modes, const double* history,
    const int64_t* final_targets, int64_t final_count, int threads) {
    try {
        if (count<1 || trips<1 || modes<1 || threads<1 || final_count<1 || state_offsets[1]!=1
            || (rewards && !derivatives)) return 1;
        int64_t width=0;
        for (int64_t t=0;t<=trips;++t) {
            int64_t size=state_offsets[t+1]-state_offsets[t];
            if (size<1) return 1;
            width=std::max(width,size);
        }
        for (int64_t t=0;t<trips;++t) {
            if (edge_offsets[t+1]<=edge_offsets[t]) return 1;
            for (int64_t e=edge_offsets[t];e<edge_offsets[t+1];++e)
                if (sources[e]<0 || sources[e]>=state_offsets[t+1]-state_offsets[t]
                    || targets[e]<0 || targets[e]>=state_offsets[t+2]-state_offsets[t+1]
                    || edge_modes[e]<0 || edge_modes[e]>=modes) return 1;
        }
        for (int64_t i=0;i<final_count;++i)
            if (final_targets[i]<0 || final_targets[i]>=state_offsets[trips+1]-state_offsets[trips]) return 1;
        // Small groups stay serial; large groups share the caller's thread budget.
        int workers=count<1024 ? 1 : int(std::min<int64_t>(threads,count/256));
        std::vector<Workspace> work;
        for (int i=0;i<workers;++i) work.emplace_back(state_offsets[trips+1],width);
        std::fill(probabilities,probabilities+count*trips*modes,0.);
        if (derivatives) std::fill(derivatives,derivatives+count*trips*modes,0.);
        int failed=0;
        #pragma omp parallel for num_threads(workers) schedule(static) reduction(|:failed)
        for (int64_t person=0;person<count;++person) {
            auto& w=work[omp_get_thread_num()];
            auto base=person*trips*modes;
            std::fill(w.alpha.begin(),w.alpha.end(),negative_infinity);
            std::fill(w.forward_reward.begin(),w.forward_reward.end(),0.);
            w.alpha[0]=0.;
            for (int64_t t=0;t<trips;++t) {
                auto before=state_offsets[t], after=state_offsets[t+1];
                auto size=state_offsets[t+2]-after;
                std::fill(w.maximum.begin(),w.maximum.begin()+size,negative_infinity);
                std::fill(w.sum.begin(),w.sum.begin()+size,0.);
                for (int64_t e=edge_offsets[t];e<edge_offsets[t+1];++e) {
                    double score=w.alpha[before+sources[e]]+utilities[base+t*modes+edge_modes[e]]+history[e];
                    w.maximum[targets[e]]=std::max(w.maximum[targets[e]],score);
                }
                for (int64_t e=edge_offsets[t];e<edge_offsets[t+1];++e) {
                    auto target=targets[e], index=base+t*modes+edge_modes[e];
                    double score=w.alpha[before+sources[e]]+utilities[index]+history[e];
                    if (!std::isfinite(score)) continue;
                    double p=std::exp(score-w.maximum[target]);
                    w.sum[target]+=p;
                    if (rewards) w.forward_reward[after+target]+=p*(w.forward_reward[before+sources[e]]+rewards[index]);
                }
                for (int64_t target=0;target<size;++target) if (w.sum[target]>0) {
                    w.alpha[after+target]=w.maximum[target]+std::log(w.sum[target]);
                    if (rewards) w.forward_reward[after+target]/=w.sum[target];
                }
            }
            auto terminal=state_offsets[trips];
            double maximum=negative_infinity, total=0., expected_reward=0.;
            for (int64_t i=0;i<final_count;++i) maximum=std::max(maximum,w.alpha[terminal+final_targets[i]]);
            if (!std::isfinite(maximum)) { failed|=2; continue; }
            for (int64_t i=0;i<final_count;++i) {
                double p=std::exp(w.alpha[terminal+final_targets[i]]-maximum);
                total+=p;
                if (rewards) expected_reward+=p*w.forward_reward[terminal+final_targets[i]];
            }
            double log_z=maximum+std::log(total);
            expected_reward/=total;
            std::fill(w.beta.begin(),w.beta.end(),negative_infinity);
            std::fill(w.reward.begin(),w.reward.end(),0.);
            for (int64_t i=0;i<final_count;++i) w.beta[final_targets[i]]=0.;
            for (int64_t t=trips;t-->0;) {
                auto before=state_offsets[t], size=state_offsets[t+1]-before;
                std::fill(w.maximum.begin(),w.maximum.begin()+size,negative_infinity);
                std::fill(w.sum.begin(),w.sum.begin()+size,0.);
                std::fill(w.previous.begin(),w.previous.begin()+size,negative_infinity);
                std::fill(w.previous_reward.begin(),w.previous_reward.begin()+size,0.);
                for (int64_t e=edge_offsets[t];e<edge_offsets[t+1];++e) {
                    double score=utilities[base+t*modes+edge_modes[e]]+history[e]+w.beta[targets[e]];
                    w.maximum[sources[e]]=std::max(w.maximum[sources[e]],score);
                }
                for (int64_t e=edge_offsets[t];e<edge_offsets[t+1];++e) {
                    auto source=sources[e], target=targets[e], index=base+t*modes+edge_modes[e];
                    double score=utilities[index]+history[e]+w.beta[target];
                    if (!std::isfinite(score)) continue;
                    double conditional=std::exp(score-w.maximum[source]);
                    w.sum[source]+=conditional;
                    if (rewards) w.previous_reward[source]+=conditional*(rewards[index]+w.reward[target]);
                    double probability=std::exp(w.alpha[before+source]+score-log_z);
                    probabilities[index]+=probability;
                    if (rewards) derivatives[index]+=probability*(w.forward_reward[before+source]+rewards[index]
                                                                 +w.reward[target]-expected_reward);
                }
                for (int64_t source=0;source<size;++source) if (w.sum[source]>0) {
                    w.previous[source]=w.maximum[source]+std::log(w.sum[source]);
                    if (rewards) w.previous_reward[source]/=w.sum[source];
                }
                w.beta.swap(w.previous); w.reward.swap(w.previous_reward);
            }
        }
        return failed;
    } catch (...) { return 3; }
}
