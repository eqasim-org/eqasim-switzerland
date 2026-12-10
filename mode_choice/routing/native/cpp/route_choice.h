#pragma once
#include <array>

namespace native_routing {
// Hour-local packed paths bound construction memory and preserve demand order.
struct HourRoutes {
    size_t begin=0, end=0;
    std::vector<uint64_t> trips{0}, offsets{0}, counters{0};
    std::vector<unsigned> arcs, counted;
    std::vector<unsigned> flow_arcs, flow_paths;
    std::vector<uint64_t> flow_offsets{0};
    std::vector<std::array<double,4>> features;
    std::vector<double> duration, distance, fixed, log_size;
    uint64_t bytes() const {
        return (trips.capacity()+offsets.capacity()+counters.capacity()+flow_offsets.capacity())*8
             +(arcs.capacity()+counted.capacity()+flow_arcs.capacity()+flow_paths.capacity())*4
             +features.capacity()*sizeof(std::array<double,4>)
             +(duration.capacity()+distance.capacity()+fixed.capacity()+log_size.capacity())*8;
    }
};
struct RouteCandidate { Path path; double cost=0.; };

class RouteChoice {
    MemoryAssignment& a;
    std::vector<double> attributes, saved_state, saved_statistics;
    std::array<double,4> saved_parameters{};
    std::vector<int32_t> count_map;
    std::array<HourRoutes,24> hours;
    unsigned counters, max_paths;
    double temperature;
    uint64_t max_bytes;
    unsigned random_probes=0;
    double cost_noise=0., max_detour=std::numeric_limits<double>::infinity();
    uint64_t generation=0;
    bool initialized=false;
public:
    RouteChoice(MemoryAssignment& assignment,const double* features,const int32_t* remap,
                unsigned count,unsigned paths,double scale,uint64_t limit)
      : a(assignment),attributes(features,features+3*a.g.tail.size()),
        count_map(remap,remap+a.g.tail.size()),counters(count),max_paths(paths),temperature(scale),max_bytes(limit) {
        require(count>0 && paths>0 && paths<=16 && std::isfinite(scale) && scale>0,"Invalid route-choice settings");
        for (double x:attributes) require(std::isfinite(x) && x>=0,"Invalid static route feature");
        for (int32_t x:count_map) require(x>=-1 && (x<0 || unsigned(x)<count),"Invalid route count projection");
    }
    void diversity(unsigned probes,double noise,double detour) {
        require(probes<=32 && std::isfinite(noise) && noise>=0 && noise<=1
                && std::isfinite(detour) && detour>=1,"Invalid route diversity settings");
        random_probes=probes; cost_noise=noise; max_detour=detour;
    }
    void perturb(const double* theta,unsigned probe) {
        parameters(theta);
        // A stateless keyed draw per physical arc: repeatable across thread counts.
        uint64_t key=splitmix(a.s.seed)^splitmix(generation)^splitmix(uint64_t(probe)+0xbed450ULL);
        #pragma omp parallel for num_threads(a.s.threads) schedule(static)
        for (size_t arc=0;arc<a.g.tail.size();++arc) {
            double base=a.time[arc]+theta[0]*a.g.length[arc]/10+a.preference_cost[arc];
            double factor=std::exp(cost_noise*(2*uniform(key^splitmix(arc))-1));
            // Fixed toll/border costs and physical travel times never change.
            a.preference_cost[arc]+=(factor-1)*base;
        }
    }
    void parameters(const double* theta) {
        for (unsigned k=0;k<4;++k) {
            require(std::isfinite(theta[k]) && theta[k]>=0,"Route coefficients must be finite and nonnegative");
            a.route_parameters[k]=theta[k];
        }
        a.preference_cost.resize(a.g.tail.size());
        #pragma omp parallel for num_threads(a.s.threads) schedule(static)
        for (size_t arc=0;arc<a.g.tail.size();++arc)
            a.preference_cost[arc]=theta[1]*attributes[arc*3]+theta[2]*attributes[arc*3+1]+theta[3]*attributes[arc*3+2];
        a.cached_class=invalid_id; ++a.time_version;
    }
    uint64_t bytes() const {
        uint64_t n=attributes.capacity()*8+count_map.capacity()*4+(saved_state.capacity()+saved_statistics.capacity())*8;
        for (const auto& h:hours) n+=h.bytes();
        return n;
    }
    uint64_t paths() const { uint64_t n=0; for (const auto& h:hours) n+=h.features.size(); return n; }
    double cost(const Path& path,unsigned cls,const double* theta) const {
        double result=0;
        for (unsigned arc:path.arcs) {
            result+=a.arc_time(arc,cls)+theta[0]*a.g.length[arc]/10
                    +theta[1]*attributes[arc*3]+theta[2]*attributes[arc*3+1]+theta[3]*attributes[arc*3+2]
                    +a.g.toll[arc]*3600/a.s.tolls_value_of_time+a.g.border[arc];
        }
        return result;
    }
    void transpose(HourRoutes& h) {
        // Build once: link -> route incidences, in a fixed order independent of threads.
        require(h.features.size()<invalid_id,"Too many hourly route alternatives for uint32 indexing");
        std::vector<uint64_t> positions(a.g.tail.size(),0);
        for (unsigned arc:h.arcs) ++positions[arc];
        size_t active=0;
        for (uint64_t count:positions) active+=count>0;
        uint64_t extra=active*(4+8)+h.arcs.size()*4+8;
        require(bytes()+h.bytes()+extra<=max_bytes,"Route-flow transpose exceeds the route-pool memory budget");
        h.flow_arcs.reserve(active); h.flow_offsets.reserve(active+1);
        for (size_t arc=0;arc<positions.size();++arc) if (positions[arc]) {
            h.flow_arcs.push_back(arc);
            h.flow_offsets.push_back(h.flow_offsets.back()+positions[arc]);
            positions[arc]=h.flow_offsets[h.flow_offsets.size()-2];
        }
        h.flow_paths.resize(h.arcs.size());
        for (size_t r=0;r<h.features.size();++r)
            for (uint64_t q=h.offsets[r];q<h.offsets[r+1];++q)
                h.flow_paths[positions[h.arcs[q]]++]=r;
    }
    void build(const double* theta,const double* variants,unsigned variant_count) {
        require(variant_count>0 && variant_count<=32,"Invalid route variant count");
        auto started=Clock::now();
        std::cout<<"Native route pool starting generation="<<generation+1<<" deterministic_probes="<<variant_count
                 <<" random_probes="<<(cost_noise>0 ? random_probes : 0)<<" max_paths="<<max_paths<<std::endl;
        size_t cursor=0;
        for (unsigned hour=0;hour<24;++hour) {
            auto stamp=Clock::now();
            HourRoutes next; next.begin=cursor;
            std::vector<size_t> ids;
            while (cursor<a.d.origin.size() && a.d.hour[cursor]==hour) ids.push_back(cursor++);
            next.end=cursor;
            if (ids.empty()) { hours[hour]=std::move(next); continue; }
            std::copy(a.hourly.begin()+hour*a.time.size(),a.hourly.begin()+(hour+1)*a.time.size(),a.time.begin());
            std::fill(a.flow.begin(),a.flow.end(),0.);
            std::vector<std::vector<RouteCandidate>> candidates(ids.size());
            auto& old=hours[hour];
            if (old.end>old.begin) {
                require(old.begin==next.begin && old.end==next.end,"Changed native demand in route pool");
                for (size_t j=0;j<ids.size();++j) for (uint64_t r=old.trips[j];r<old.trips[j+1];++r)
                    candidates[j].push_back({{std::vector<unsigned>(old.arcs.begin()+old.offsets[r],old.arcs.begin()+old.offsets[r+1]),true},0.});
            } else if (a.offsets.back()) {
                for (size_t j=0;j<ids.size();++j) {
                    size_t i=ids[j];
                    if (a.reachable[i]) candidates[j].push_back({{std::vector<unsigned>(a.arcs.begin()+a.offsets[i],a.arcs.begin()+a.offsets[i+1]),true},0.});
                }
            }
            // Each metric is shared by all trips; only shortest-path queries parallelize.
            unsigned randomized=cost_noise>0 ? random_probes : 0;
            for (unsigned v=0;v<variant_count+randomized;++v) {
                if (v<variant_count) parameters(variants+4*v);
                else perturb(theta,v-variant_count);
                std::vector<Path> queried(ids.size());
                a.reroute(ids,queried,*a.persistent_metric,0,true,true);
                for (size_t j=0;j<ids.size();++j) if (queried[j].reachable) {
                    bool duplicate=false;
                    for (const auto& candidate:candidates[j]) if (candidate.path.arcs==queried[j].arcs) { duplicate=true; break; }
                    if (!duplicate) candidates[j].push_back({std::move(queried[j]),0.});
                }
            }
            old=HourRoutes(); // Release the previous hour pool before packing its replacement.
            #pragma omp parallel for num_threads(a.s.threads) schedule(static)
            for (size_t j=0;j<ids.size();++j) {
                auto& options=candidates[j]; unsigned cls=a.d.cls[ids[j]];
                for (auto& candidate:options) candidate.cost=cost(candidate.path,cls,theta);
                std::sort(options.begin(),options.end(),[](const RouteCandidate& p,const RouteCandidate& q) {
                    return p.cost<q.cost || (p.cost==q.cost && p.path.arcs<q.path.arcs);
                });
                if (!options.empty()) {
                    double limit=max_detour*options.front().cost;
                    options.erase(std::upper_bound(options.begin(),options.end(),limit,
                        [](double value,const RouteCandidate& candidate) {return value<candidate.cost;}),options.end());
                }
                if (options.size()>max_paths) options.resize(max_paths);
            }
            // Prefix sizes once, then workers fill disjoint CSR slices without atomics.
            next.trips.resize(ids.size()+1,0);
            for (size_t j=0;j<ids.size();++j) next.trips[j+1]=next.trips[j]+candidates[j].size();
            size_t paths=next.trips.back();
            next.offsets.resize(paths+1,0); next.counters.resize(paths+1,0);
            for (size_t j=0;j<ids.size();++j) for (size_t k=0;k<candidates[j].size();++k) {
                size_t r=next.trips[j]+k; const auto& path=candidates[j][k].path;
                next.offsets[r+1]=next.offsets[r]+path.arcs.size();
                size_t count=0; for (unsigned arc:path.arcs) count+=count_map[arc]>=0;
                next.counters[r+1]=next.counters[r]+count;
            }
            uint64_t estimate=next.bytes()+next.offsets.back()*4+next.counters.back()*4+paths*(sizeof(std::array<double,4>)+4*8);
            require(bytes()+estimate<=max_bytes,"Route pool exceeds mode_choice_routing_calibration_max_pool_gib; reduce max_paths or increase the budget");
            next.arcs.resize(next.offsets.back()); next.counted.resize(next.counters.back());
            next.features.resize(paths); next.duration.resize(paths); next.distance.resize(paths);
            next.fixed.resize(paths); next.log_size.resize(paths);
            #pragma omp parallel num_threads(a.s.threads)
            {
              std::vector<unsigned char> frequency(a.g.tail.size(),0);
              std::vector<unsigned> touched;
              #pragma omp for schedule(static)
              for (size_t j=0;j<ids.size();++j) {
                const auto& options=candidates[j]; unsigned cls=a.d.cls[ids[j]];
                touched.clear();
                for (const auto& candidate:options) for (unsigned arc:candidate.path.arcs) {
                    if (!frequency[arc]) touched.push_back(arc);
                    ++frequency[arc];
                }
                for (size_t k=0;k<options.size();++k) {
                    const auto& path=options[k].path; size_t r=next.trips[j]+k;
                    std::array<double,4> f{}; double duration=0,distance=0,fixed=0,ps=0;
                    uint64_t counter=next.counters[r];
                    for (unsigned arc:path.arcs) {
                        duration+=a.arc_time(arc,cls); distance+=a.g.length[arc];
                        f[0]+=a.g.length[arc]/10;
                        for (unsigned k=0;k<3;++k) f[k+1]+=attributes[arc*3+k];
                        fixed+=a.g.toll[arc]*3600/a.s.tolls_value_of_time+a.g.border[arc];
                        ps+=a.g.length[arc]/frequency[arc];
                        if (count_map[arc]>=0) next.counted[counter++]=unsigned(count_map[arc]);
                    }
                    std::copy(path.arcs.begin(),path.arcs.end(),next.arcs.begin()+next.offsets[r]);
                    next.features[r]=f; next.duration[r]=duration; next.distance[r]=distance;
                    next.fixed[r]=fixed; next.log_size[r]=std::log(distance>0 ? std::max(ps/distance,1e-15) : 1.);
                }
                for (unsigned arc:touched) frequency[arc]=0;
              }
            }
            transpose(next);
            hours[hour]=std::move(next);
            require(bytes()<=max_bytes,"Route pool memory budget exceeded");
            std::cout<<"Native route pool hour="<<hour<<" trips="<<ids.size()<<" paths="<<hours[hour].features.size()
                     <<" seconds="<<seconds(stamp)<<std::endl;
        }
        parameters(theta);
        initialized=true;
        ++generation;
        std::cout<<"Native route pool finished generation="<<generation<<" paths="<<paths()
                 <<" mean_paths="<<double(paths())/std::max(size_t(1),a.d.origin.size())
                 <<" max_paths="<<max_paths<<" random_probes="<<random_probes<<" cost_noise="<<cost_noise
                 <<" max_detour="<<max_detour<<" bytes="<<bytes()<<" seconds="<<seconds(started)<<std::endl;
    }
    void probabilities(const HourRoutes& h,size_t trip,const double* theta,double* p) const {
        uint64_t begin=h.trips[trip],end=h.trips[trip+1]; double maximum=-std::numeric_limits<double>::infinity();
        for (uint64_t r=begin;r<end;++r) {
            double c=h.duration[r]+h.fixed[r];
            for (unsigned k=0;k<4;++k) c+=theta[k]*h.features[r][k];
            p[r-begin]=-c/temperature+h.log_size[r]; maximum=std::max(maximum,p[r-begin]);
        }
        double total=0;
        for (uint64_t r=begin;r<end;++r) total+=(p[r-begin]=std::exp(p[r-begin]-maximum));
        for (uint64_t r=begin;r<end;++r) p[r-begin]/=total;
    }
    void evaluate(const double* theta,double* flows,double* jacobian) const {
        require(initialized,"No route alternatives have been prepared");
        for (unsigned k=0;k<4;++k) require(std::isfinite(theta[k]) && theta[k]>=0,"Invalid route coefficients");
        std::vector<std::vector<double>> local(a.s.threads,std::vector<double>(counters*5,0.));
        for (const auto& h:hours) {
            if (h.begin==h.end) continue;
            #pragma omp parallel num_threads(a.s.threads)
            {
                auto& output=local[omp_get_thread_num()];
                #pragma omp for schedule(static)
                for (size_t j=0;j<h.end-h.begin;++j) {
                    double weight=a.d.weight[h.begin+j]/a.s.sample_size;
                    if (weight==0 || h.trips[j]==h.trips[j+1]) continue;
                    double p[16]; probabilities(h,j,theta,p);
                    std::array<double,4> mean{};
                    for (uint64_t r=h.trips[j];r<h.trips[j+1];++r)
                        for (unsigned k=0;k<4;++k) mean[k]+=p[r-h.trips[j]]*h.features[r][k];
                    for (uint64_t r=h.trips[j];r<h.trips[j+1];++r) {
                        double amount=weight*p[r-h.trips[j]];
                        for (uint64_t q=h.counters[r];q<h.counters[r+1];++q) {
                            unsigned link=h.counted[q]; output[link*5]+=amount;
                            for (unsigned k=0;k<4;++k)
                                output[link*5+1+k]-=amount*(h.features[r][k]-mean[k])/temperature;
                        }
                    }
                }
            }
        }
        std::fill(flows,flows+counters,0.); std::fill(jacobian,jacobian+counters*4,0.);
        for (const auto& output:local) for (unsigned link=0;link<counters;++link) {
            flows[link]+=output[link*5];
            for (unsigned k=0;k<4;++k) jacobian[link*4+k]+=output[link*5+1+k];
        }
    }
    void cache_times(HourRoutes& h,unsigned hour) {
        const double* times=a.hourly.data()+hour*a.g.tail.size();
        #pragma omp parallel for num_threads(a.s.threads) schedule(static)
        for (size_t j=0;j<h.end-h.begin;++j) for (uint64_t r=h.trips[j];r<h.trips[j+1];++r) {
            double total=0;
            for (uint64_t q=h.offsets[r];q<h.offsets[r+1];++q) {
                unsigned arc=h.arcs[q];
                total+=a.d.cls[h.begin+j] ? std::max(times[arc],a.g.length[arc]/a.s.truck_max_speed) : times[arc];
            }
            h.duration[r]=total;
        }
    }
    void select() {
        a.arcs.clear();
        for (const auto& h:hours) for (size_t j=0;j<h.end-h.begin;++j) {
            size_t i=h.begin+j; a.offsets[i]=a.arcs.size();
            a.reachable[i]=h.trips[j]<h.trips[j+1];
            if (!a.reachable[i]) a.duration[i]=a.distance[i]=std::numeric_limits<double>::quiet_NaN();
            else {
                double p[16]; probabilities(h,j,a.route_parameters.data(),p);
                double draw=uniform(a.d.keys[i]^splitmix(a.s.seed)^0x72e1ca91ULL), cumulative=0;
                uint64_t chosen=h.trips[j+1]-1;
                for (uint64_t r=h.trips[j];r<h.trips[j+1];++r) {
                    cumulative+=p[r-h.trips[j]];
                    if (draw<cumulative) { chosen=r; break; }
                }
                a.duration[i]=h.duration[chosen]; a.distance[i]=h.distance[chosen];
                a.arcs.insert(a.arcs.end(),h.arcs.begin()+h.offsets[chosen],h.arcs.begin()+h.offsets[chosen+1]);
            }
            a.offsets[i+1]=a.arcs.size();
        }
    }
    void assign(const double* theta,unsigned iterations,double tolerance) {
        require(initialized && iterations>0 && std::isfinite(tolerance) && tolerance>0,"Invalid cached assignment request");
        parameters(theta); std::fill(a.statistics.begin(),a.statistics.end(),0.);
        for (unsigned hour=0;hour<24;++hour) {
            auto started=Clock::now(); auto& h=hours[hour];
            if (h.begin==h.end) continue;
            std::vector<double> mixture(a.g.tail.size(),0.);
            std::vector<double> amounts(h.features.size(),0.);
            double change=0,residual=0; unsigned completed=0;
            for (unsigned iteration=0;iteration<iterations;++iteration) {
                cache_times(h,hour); std::fill(a.flow.begin(),a.flow.end(),0.);
                // Route weights parallelize over trips; the transpose gathers each link independently.
                #pragma omp parallel for num_threads(a.s.threads) schedule(static)
                for (size_t j=0;j<h.end-h.begin;++j) {
                    double w=a.d.weight[h.begin+j]*a.d.pcu[h.begin+j];
                    if (h.trips[j]==h.trips[j+1]) continue;
                    if (w==0) {
                        std::fill(amounts.begin()+h.trips[j],amounts.begin()+h.trips[j+1],0.);
                        continue;
                    }
                    double p[16]; probabilities(h,j,theta,p);
                    for (uint64_t r=h.trips[j];r<h.trips[j+1];++r) amounts[r]=w*p[r-h.trips[j]];
                }
                #pragma omp parallel for num_threads(a.s.threads) schedule(static)
                for (size_t link=0;link<h.flow_arcs.size();++link) {
                    double total=0.;
                    for (uint64_t q=h.flow_offsets[link];q<h.flow_offsets[link+1];++q)
                        total+=amounts[h.flow_paths[q]];
                    a.flow[h.flow_arcs[link]]=total;
                }
                double difference=0,total=0,step=1./(iteration+1);
                for (size_t arc=0;arc<a.flow.size();++arc) {
                    difference+=std::abs(a.flow[arc]-mixture[arc]); total+=a.flow[arc];
                    mixture[arc]+=step*(a.flow[arc]-mixture[arc]); a.flow[arc]=mixture[arc];
                }
                std::copy(a.hourly.begin()+hour*a.time.size(),a.hourly.begin()+(hour+1)*a.time.size(),a.time.begin());
                // Also check unused/probe links: zero flow must not hide stale congestion.
                residual=a.refresh(); change=total>0 ? difference/total : 0.;
                std::copy(a.time.begin(),a.time.end(),a.hourly.begin()+hour*a.time.size()); completed=iteration+1;
                if (iteration && change<=tolerance && residual<=tolerance) break;
            }
            cache_times(h,hour); a.statistics[hour*5+1]=seconds(started); a.statistics[hour*5+4]=std::max(change,residual);
            if (h.end>h.begin) std::cout<<"Native cached assignment hour="<<hour<<" iterations="<<completed
                <<" flow_change="<<change<<" time_residual="<<residual<<" seconds="<<seconds(started)<<std::endl;
        }
        select();
    }
    void snapshot(unsigned action) {
        if (action==0) {
            saved_state=a.hourly; saved_parameters=a.route_parameters; saved_statistics=a.statistics;
        }
        else if (action==1) {
            require(saved_state.size()==a.hourly.size(),"No routing proposal checkpoint");
            a.hourly=saved_state; a.statistics=saved_statistics; parameters(saved_parameters.data());
            for (unsigned hour=0;hour<24;++hour) cache_times(hours[hour],hour);
            select();
        } else if (action==2) {
            std::vector<double>().swap(saved_state); std::vector<double>().swap(saved_statistics);
        }
        else throw std::runtime_error("Invalid routing checkpoint action");
    }
};
}
