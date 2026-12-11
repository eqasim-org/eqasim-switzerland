// Persistent C ABI: packed routes and hourly congestion, without intermediate text.
#include "assignment.h"
#include <memory>
#include <tuple>

namespace native_routing {
class MemoryAssignment : public Assignment {
    friend class RouteChoice;
    std::unique_ptr<CustomizableContractionHierarchyMetric> persistent_metric;
public:
    std::vector<double> hourly, duration, distance, statistics;
    std::vector<uint64_t> offsets, edge_offsets;
    std::vector<unsigned> arcs, edge_rows, edge_links, multiplicities;
    std::vector<unsigned char> reachable;

    MemoryAssignment(const Graph& graph, const Demand& demand, const Settings& settings, const double* initial)
      : Assignment(graph,demand,settings,"","","",true), hourly(initial,initial+24*graph.tail.size()),
        duration(demand.origin.size()), distance(demand.origin.size()), statistics(24*5,0),
        offsets(demand.origin.size()+1,0), reachable(demand.origin.size(),0) {
        for (size_t i=0;i<hourly.size();++i) {
            const size_t a = i % g.tail.size();
            require(std::isfinite(hourly[i]) && hourly[i]>=g.free_time[a], "Invalid initial hourly state");
            hourly[i] = bounded_congestion_time(hourly[i], g.free_time[a], g.length[a], s.min_speed);
        }
        persistent_metric=std::make_unique<CustomizableContractionHierarchyMetric>(cch,routing_weights());
    }

    void rescale_times(const std::vector<double>& ratios) {
        #pragma omp parallel for num_threads(s.threads) schedule(static)
        for (size_t i=0;i<hourly.size();++i) {
            const size_t a = i % ratios.size();
            hourly[i] = bounded_congestion_time(hourly[i] * ratios[a], g.free_time[a], g.length[a], s.min_speed);
        }
        cached_class=invalid_id; ++time_version;
    }
    void time_only() { route_parameters.fill(0.); preference_cost.clear(); cached_class=invalid_id; ++time_version; }
    void refresh_memory(bool loaded_assignment=true) {
        auto total=Clock::now();
        arcs.clear(); std::fill(statistics.begin(),statistics.end(),0);
        size_t cursor=0;
        auto& metric=*persistent_metric;
        for (unsigned hour=0;hour<24;++hour) {
            auto started=Clock::now();
            std::vector<size_t> ids;
            while (cursor<d.origin.size() && d.hour[cursor]==hour) ids.push_back(cursor++);
            if (!loaded_assignment && ids.empty()) continue;
            std::copy(hourly.begin()+hour*time.size(),hourly.begin()+(hour+1)*time.size(),time.begin());
            std::fill(flow.begin(),flow.end(),0);
            cached_class=invalid_id; ++time_version;
            std::vector<Path> paths(ids.size());
            auto stamp=Clock::now();
            size_t assigned=reroute(ids,paths,metric,0,false,!loaded_assignment);
            double routing_seconds=seconds(stamp);
            stamp=Clock::now(); double residual=loaded_assignment ? refresh() : 0., vdf_seconds=seconds(stamp);
            stamp=Clock::now(); size_t alternatives=loaded_assignment ? reroute(ids,paths,metric,0,true,true) : 0;
            double probe_seconds=seconds(stamp);
            stamp=Clock::now();
            for (size_t j=0;j<ids.size();++j) {
                size_t i=ids[j]; const auto& path=paths[j];
                offsets[i]=arcs.size(); reachable[i]=path.reachable;
                duration[i]=distance[i]=0;
                if (!path.reachable) duration[i]=distance[i]=std::numeric_limits<double>::quiet_NaN();
                for (unsigned a:path.arcs) { duration[i]+=arc_time(a,d.cls[i]); distance[i]+=g.length[a]; }
                arcs.insert(arcs.end(),path.arcs.begin(),path.arcs.end());
                offsets[i+1]=arcs.size();
            }
            std::copy(time.begin(),time.end(),hourly.begin()+hour*time.size());
            double packing_seconds=seconds(stamp);
            statistics[hour*5]=routing_seconds; statistics[hour*5+1]=vdf_seconds;
            statistics[hour*5+2]=probe_seconds; statistics[hour*5+3]=packing_seconds; statistics[hour*5+4]=residual;
            std::cout << "Native memory CCH hour=" << hour << " assigned=" << assigned << " alternatives=" << alternatives
                      << " routing=" << routing_seconds << "s vdf=" << vdf_seconds << "s probes=" << probe_seconds
                      << "s packing=" << packing_seconds << "s elapsed=" << seconds(started) << "s" << std::endl;
        }
        require(cursor==d.origin.size(),"Unprocessed native trips");
        std::cout << "Native memory CCH finished trips=" << cursor << " path_arcs=" << arcs.size()
                  << " retained_buffers=" << memory_bytes() << " bytes total=" << seconds(total) << "s" << std::endl;
    }

    void envelopes(const int32_t* batch, const unsigned char* available, double expansion,
                   double* background, double* background_pcu, double* maximum, double* maximum_pcu) const {
        for (size_t i=0;i<d.origin.size();++i) {
            if (!reachable[i] || (batch[i]>=0 && !available[i])) continue;
            double w=(batch[i]<0 ? d.weight[i] : 1.)*expansion;
            for (uint64_t j=offsets[i];j<offsets[i+1];++j) {
                unsigned a=arcs[j]; maximum[a]+=w; maximum_pcu[a]+=w*d.pcu[i];
                if (batch[i]<0) { background[a]+=w; background_pcu[a]+=w*d.pcu[i]; }
            }
        }
    }

    void collect(const int32_t* batch, const unsigned* rows, const unsigned char* available,
                 size_t batches, const int32_t* remap) {
        using Edge=std::tuple<unsigned,unsigned,unsigned>;
        std::vector<std::vector<Edge>> selected(batches);
        std::vector<unsigned> links;
        for (size_t i=0;i<d.origin.size();++i) {
            if (batch[i]<0 || !available[i] || !reachable[i]) continue;
            require(size_t(batch[i])<batches,"Invalid native batch index");
            links.clear();
            for (uint64_t j=offsets[i];j<offsets[i+1];++j) {
                int32_t link=remap[arcs[j]]; if (link>=0) links.push_back(unsigned(link));
            }
            std::sort(links.begin(),links.end());
            for (size_t j=0;j<links.size();) {
                size_t end=j+1; while (end<links.size() && links[end]==links[j]) ++end;
                selected[batch[i]].emplace_back(rows[i],links[j],unsigned(end-j)); j=end;
            }
        }
        edge_rows.clear(); edge_links.clear(); multiplicities.clear(); edge_offsets.assign(batches+1,0);
        for (size_t b=0;b<batches;++b) {
            std::sort(selected[b].begin(),selected[b].end());
            for (const auto& edge:selected[b]) {
                edge_rows.push_back(std::get<0>(edge)); edge_links.push_back(std::get<1>(edge));
                multiplicities.push_back(std::get<2>(edge));
            }
            edge_offsets[b+1]=edge_rows.size();
        }
    }

    uint64_t memory_bytes() const {
        return (hourly.capacity()+duration.capacity()+distance.capacity()+statistics.capacity()+preference_cost.capacity())*sizeof(double)
             +(offsets.capacity()+edge_offsets.capacity())*sizeof(uint64_t)+reachable.capacity()
             +(arcs.capacity()+edge_rows.capacity()+edge_links.capacity()+multiplicities.capacity())*sizeof(unsigned);
    }

    void export_final(const std::string& input,const std::string& output) {
        metadata.open(input+"/metadata.csv"); routes.open(output+"/car_routes.csv");
        require(bool(metadata) && bool(routes),"Cannot open final routing export");
        std::string header; require(bool(std::getline(metadata,header)),"Missing native metadata");
        routes << std::setprecision(17) << header << ",travel_time,travel_distance,route,origin_link_id,destination_link_id,link_count\n";
        std::fill(flow.begin(),flow.end(),0);
        size_t cursor=0;
        for (unsigned hour=0;hour<24;++hour) {
            std::copy(hourly.begin()+hour*time.size(),hourly.begin()+(hour+1)*time.size(),time.begin());
            std::vector<size_t> ids; std::vector<Path> paths;
            while (cursor<d.origin.size() && d.hour[cursor]==hour) {
                size_t i=cursor++; ids.push_back(i);
                paths.push_back({std::vector<unsigned>(arcs.begin()+offsets[i],arcs.begin()+offsets[i+1]),bool(reachable[i])});
            }
            export_hour(hour,ids,paths);
        }
        routes.flush(); require(bool(routes),"Final native route export failed");
        std::string extra; require(!std::getline(metadata,extra),"Extra final request metadata");
        metadata.close(); routes.close();
        save_vector(output+"/travel_times.bin",hourly);
    }
};

}
#include "route_choice.h"
namespace native_routing {

struct MemoryEngine {
    Graph graph; Demand demand; Settings settings; MemoryAssignment assignment;
    std::unique_ptr<RouteChoice> choices;
    std::vector<double> baseline_free_time, speed_factors;
    MemoryEngine(const char* g,const char* d,const char* s,const double* initial)
      : graph(g),demand(d),settings(s),assignment(graph,demand,settings,initial), baseline_free_time(graph.free_time), speed_factors(graph.tail.size(),1.) {}
};
thread_local std::string memory_error;
}

extern "C" {
const char* nr_error() { return native_routing::memory_error.c_str(); }
void* nr_create(const char* g,const char* d,const char* s,const double* initial,uint64_t count) {
    try {
        native_routing::require(count==24*RoutingKit::load_vector<unsigned>(std::string(g)+"/tail.bin").size(),"Misaligned hourly state");
        return new native_routing::MemoryEngine(g,d,s,initial);
    } catch (const std::exception& e) { native_routing::memory_error=e.what(); return nullptr; }
}
void nr_destroy(void* handle) { delete static_cast<native_routing::MemoryEngine*>(handle); }
uint64_t nr_size(void* handle,int field) {
    auto& e=*static_cast<native_routing::MemoryEngine*>(handle);
    switch(field) { case 0:return e.demand.origin.size(); case 1:return e.graph.tail.size();
        case 2:return e.assignment.arcs.size(); case 3:return e.assignment.edge_rows.size();
        case 4:return e.assignment.memory_bytes()+(e.choices ? e.choices->bytes() : 0); default:return 0; }
}
const void* nr_data(void* handle,int field) {
    auto& a=static_cast<native_routing::MemoryEngine*>(handle)->assignment;
    switch(field) {
        case 0:return a.hourly.data(); case 1:return a.duration.data(); case 2:return a.distance.data();
        case 3:return a.reachable.data(); case 4:return a.offsets.data(); case 5:return a.arcs.data();
        case 6:return a.edge_offsets.data(); case 7:return a.edge_rows.data(); case 8:return a.edge_links.data();
        case 9:return a.multiplicities.data(); case 10:return a.statistics.data(); default:return nullptr;
    }
}
int nr_speeds(void* handle,const double* factors,uint64_t count) {
    try {
        auto& e=*static_cast<native_routing::MemoryEngine*>(handle);
        native_routing::require(count==e.graph.tail.size(),"Misaligned speed factors");
        std::vector<double> ratios(count);
        for(size_t i=0;i<count;++i) native_routing::require(std::isfinite(factors[i]) && factors[i]>0,"Invalid speed factor");
        for(size_t i=0;i<count;++i) {
            ratios[i]=e.speed_factors[i]/factors[i];
            e.graph.free_time[i]=e.baseline_free_time[i]/factors[i]; e.speed_factors[i]=factors[i];
        }
        e.assignment.rescale_times(ratios); return 0;
    } catch(const std::exception& e) {native_routing::memory_error=e.what();return 1;}
}
int nr_probe(void* handle,const double* times,uint64_t count) {
    try {
        auto& e=*static_cast<native_routing::MemoryEngine*>(handle);
        native_routing::require(count==e.assignment.hourly.size(),"Misaligned probe state");
        for(size_t i=0;i<count;++i) native_routing::require(std::isfinite(times[i]) && times[i]>=0,"Invalid probe time");
        std::copy(times,times+count,e.assignment.hourly.begin());
        std::fill(e.graph.toll.begin(),e.graph.toll.end(),0.);
        std::fill(e.graph.border.begin(),e.graph.border.end(),0.);
        e.assignment.time_only(); e.assignment.refresh_memory(false); return 0;
    } catch(const std::exception& e) {native_routing::memory_error=e.what();return 1;}
}
int nr_probe_exposures(void* handle,const unsigned* groups,unsigned n,const double* factors,double* output) {
    try {
        auto& e=*static_cast<native_routing::MemoryEngine*>(handle);auto& a=e.assignment;
        native_routing::require(n>0,"No speed groups");
        for(unsigned k=0;k<n;++k) native_routing::require(std::isfinite(factors[k]) && factors[k]>0,"Invalid speed group factor");
        for(size_t k=0;k<e.graph.tail.size();++k) native_routing::require(groups[k]<n,"Invalid speed group");
        std::fill(output,output+e.demand.origin.size()*n,0.);
        #pragma omp parallel for num_threads(e.settings.threads) schedule(static)
        for(size_t i=0;i<e.demand.origin.size();++i)
            for(uint64_t j=a.offsets[i];j<a.offsets[i+1];++j) {
                unsigned arc=a.arcs[j],g=groups[arc];
                output[i*n+g]+=a.hourly[e.demand.hour[i]*e.graph.tail.size()+arc]*factors[g];
            }
        return 0;
    } catch(const std::exception& e) {native_routing::memory_error=e.what();return 1;}
}
int nr_refresh(void* handle,const double* weights,uint64_t count) {
    try {
        auto& e=*static_cast<native_routing::MemoryEngine*>(handle);
        native_routing::require(count==e.demand.weight.size(),"Misaligned memory demand weights");
        for (size_t i=0;i<count;++i) native_routing::require(std::isfinite(weights[i]) && weights[i]>=0,"Invalid probability weight");
        std::copy(weights,weights+count,e.demand.weight.begin()); e.assignment.refresh_memory(); return 0;
    } catch (const std::exception& e) { native_routing::memory_error=e.what(); return 1; }
}
int nr_envelopes(void* handle,const int32_t* batch,const unsigned char* available,double expansion,double* bg,double* bgpcu,double* hi,double* hipcu) {
    try { static_cast<native_routing::MemoryEngine*>(handle)->assignment.envelopes(batch,available,expansion,bg,bgpcu,hi,hipcu); return 0; }
    catch (const std::exception& e) { native_routing::memory_error=e.what(); return 1; }
}
int nr_collect(void* handle,const int32_t* batch,const unsigned* rows,const unsigned char* available,uint64_t batches,const int32_t* remap) {
    try { static_cast<native_routing::MemoryEngine*>(handle)->assignment.collect(batch,rows,available,batches,remap); return 0; }
    catch (const std::exception& e) { native_routing::memory_error=e.what(); return 1; }
}
int nr_export(void* handle,const char* input,const char* output) {
    try { static_cast<native_routing::MemoryEngine*>(handle)->assignment.export_final(input,output); return 0; }
    catch (const std::exception& e) { native_routing::memory_error=e.what(); return 1; }
}
int nr_choice_create(void* handle,const double* features,const int32_t* remap,uint64_t arcs,
                     unsigned counters,unsigned paths,double temperature,uint64_t max_bytes) {
    try {
        auto& e=*static_cast<native_routing::MemoryEngine*>(handle);
        native_routing::require(arcs==e.graph.tail.size(),"Misaligned static route features");
        e.choices=std::make_unique<native_routing::RouteChoice>(e.assignment,features,remap,counters,paths,temperature,max_bytes);
        return 0;
    } catch(const std::exception& e) { native_routing::memory_error=e.what(); return 1; }
}
int nr_choice_build(void* handle,const double* theta,const double* variants,unsigned count) {
    try {
        auto& e=*static_cast<native_routing::MemoryEngine*>(handle);
        native_routing::require(bool(e.choices),"Route calibration has not been initialized");
        e.choices->build(theta,variants,count); return 0;
    } catch(const std::exception& e) { native_routing::memory_error=e.what(); return 1; }
}
int nr_choice_diversity(void* handle,unsigned probes,double noise,double detour) {
    try {
        auto& e=*static_cast<native_routing::MemoryEngine*>(handle);
        native_routing::require(bool(e.choices),"Route calibration has not been initialized");
        e.choices->diversity(probes,noise,detour); return 0;
    } catch(const std::exception& e) { native_routing::memory_error=e.what(); return 1; }
}
int nr_choice_finish(void* handle,const double* theta) {
    try {
        auto& e=*static_cast<native_routing::MemoryEngine*>(handle);
        native_routing::require(bool(e.choices),"Route calibration has not been initialized");
        // Restore unperturbed fitted link costs before discarding the sampled pool.
        e.choices->parameters(theta);
        e.choices.reset();
        return 0;
    } catch(const std::exception& e) { native_routing::memory_error=e.what(); return 1; }
}
int nr_choice_weights(void* handle,const double* weights,uint64_t count) {
    try {
        auto& e=*static_cast<native_routing::MemoryEngine*>(handle);
        native_routing::require(count==e.demand.weight.size(),"Misaligned route probability weights");
        for(size_t i=0;i<count;++i) native_routing::require(std::isfinite(weights[i]) && weights[i]>=0,"Invalid route demand weight");
        std::copy(weights,weights+count,e.demand.weight.begin()); return 0;
    } catch(const std::exception& e) { native_routing::memory_error=e.what(); return 1; }
}
int nr_choice_evaluate(void* handle,const double* theta,double* flow,double* jacobian) {
    try {
        auto& e=*static_cast<native_routing::MemoryEngine*>(handle);
        native_routing::require(bool(e.choices),"Route calibration has not been initialized");
        e.choices->evaluate(theta,flow,jacobian); return 0;
    } catch(const std::exception& e) { native_routing::memory_error=e.what(); return 1; }
}
int nr_choice_assign(void* handle,const double* theta,unsigned iterations,double tolerance) {
    try {
        auto& e=*static_cast<native_routing::MemoryEngine*>(handle);
        native_routing::require(bool(e.choices),"Route calibration has not been initialized");
        e.choices->assign(theta,iterations,tolerance); return 0;
    } catch(const std::exception& e) { native_routing::memory_error=e.what(); return 1; }
}
int nr_choice_checkpoint(void* handle,unsigned action) {
    try {
        auto& e=*static_cast<native_routing::MemoryEngine*>(handle);
        native_routing::require(bool(e.choices),"Route calibration has not been initialized");
        e.choices->snapshot(action); return 0;
    } catch(const std::exception& e) { native_routing::memory_error=e.what(); return 1; }
}
uint64_t nr_choice_size(void* handle,unsigned field) {
    auto& e=*static_cast<native_routing::MemoryEngine*>(handle);
    if(!e.choices) return 0;
    return field==0 ? e.choices->paths() : e.choices->bytes();
}
}
