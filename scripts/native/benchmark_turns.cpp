// Benchmark production CCH queries on frozen times; verify physical paths separately.
#include "assignment.h"
#include <memory>
#include <unordered_map>

using namespace native_routing;
using Bans=std::unordered_map<uint64_t,unsigned char>;

class FrozenBenchmark : public Assignment {
public:
    FrozenBenchmark(const Graph& g,const Demand& d,const Settings& s,const std::vector<double>& coefficients,
                    const std::vector<double>& attributes)
      : Assignment(g,d,s,"","","",true) {
        require(coefficients.size()==4 && attributes.size()==3*g.tail.size(),"Invalid frozen benchmark preferences");
        for (unsigned k=0;k<4;++k) {
            require(std::isfinite(coefficients[k]) && coefficients[k]>=0,"Invalid benchmark coefficient");
            route_parameters[k]=coefficients[k];
        }
        preference_cost.resize(g.tail.size());
        for (size_t arc=0;arc<g.tail.size();++arc)
            preference_cost[arc]=coefficients[1]*attributes[3*arc]+coefficients[2]*attributes[3*arc+1]
                                 +coefficients[3]*attributes[3*arc+2];
    }
    void benchmark(const std::vector<double>& states,const Bans& bans,const std::string& output,unsigned repeats) {
        require(states.empty() || states.size()==24*time.size(),"Invalid benchmark hourly state");
        CustomizableContractionHierarchyMetric metric(cch,routing_weights());
        std::ofstream report(output);
        require(bool(report),"Cannot open benchmark result");
        report<<std::setprecision(17)<<"repeat,trips,reachable,violating_trips,disconnected_trips,query_seconds,audit_seconds,path_arcs,checksum,first_turn_violations,last_turn_violations,interior_turn_violations,non_uturn_violating_trips\n";
        for (unsigned repeat=0;repeat<repeats;++repeat) {
            size_t cursor=0,reachable=0,violating=0,disconnected=0,passages=0;
            size_t first_violations=0,last_violations=0,interior_violations=0,non_uturn_violations=0;
            uint64_t checksum=0; double query_seconds=0,audit_seconds=0;
            for (unsigned hour=0;hour<24;++hour) {
                std::vector<size_t> ids;
                while (cursor<d.origin.size() && d.hour[cursor]==hour) ids.push_back(cursor++);
                if (ids.empty()) continue;
                if (states.empty()) time=g.free_time;
                else std::copy(states.begin()+hour*time.size(),states.begin()+(hour+1)*time.size(),time.begin());
                for (size_t arc=0;arc<time.size();++arc)
                    require(std::isfinite(time[arc]) && time[arc]>=g.free_time[arc],"Invalid frozen travel time");
                cached_class=invalid_id; ++time_version;
                std::vector<Path> paths(ids.size());
                auto started=Clock::now();
                reroute(ids,paths,metric,0,true,true);
                double elapsed=seconds(started); query_seconds+=elapsed;
                started=Clock::now();
                size_t good=0,bad=0,broken=0,arcs=0; uint64_t digest=0;
                size_t first=0,last=0,interior=0,non_uturn=0;
                #pragma omp parallel for num_threads(s.threads) schedule(static) reduction(+:good,bad,broken,arcs,first,last,interior,non_uturn) reduction(^:digest)
                for (size_t j=0;j<ids.size();++j) {
                    size_t i=ids[j]; const auto& path=paths[j];
                    if (!path.reachable) continue;
                    ++good; arcs+=path.arcs.size();
                    unsigned previous=d.origin[i],mask=1u<<d.cls[i]; bool illegal=false,disconnected=false;
                    bool initial=false,final=false,middle=false,other=false; size_t index=0;
                    uint64_t hash=splitmix(i);
                    for (unsigned next:path.arcs) {
                        auto found=bans.find((uint64_t(previous)<<32)|next);
                        bool forbidden=found!=bans.end() && (found->second&mask);
                        illegal|=forbidden;
                        initial|=forbidden && index==0;
                        final|=forbidden && index+1==path.arcs.size();
                        middle|=forbidden && index>0 && index+1<path.arcs.size();
                        other|=forbidden && !(g.tail[previous]==g.head[next] && g.head[previous]==g.tail[next]);
                        disconnected|=g.head[previous]!=g.tail[next];
                        hash=splitmix(hash^next); previous=next; ++index;
                    }
                    bad+=illegal; broken+=disconnected; digest^=hash;
                    first+=initial; last+=final; interior+=middle; non_uturn+=other;
                }
                reachable+=good; violating+=bad; disconnected+=broken; passages+=arcs; checksum^=digest;
                first_violations+=first; last_violations+=last; interior_violations+=interior; non_uturn_violations+=non_uturn;
                audit_seconds+=seconds(started);
                std::cout<<"Frozen CCH edge_based="<<g.edge_based<<" repeat="<<repeat<<" hour="<<hour
                         <<" trips="<<ids.size()<<" routing="<<elapsed<<"s violating_trips="<<bad<<std::endl;
            }
            report<<repeat<<','<<d.origin.size()<<','<<reachable<<','<<violating<<','<<disconnected<<','
                  <<query_seconds<<','<<audit_seconds<<','<<passages<<','<<checksum<<','<<first_violations<<','
                  <<last_violations<<','<<interior_violations<<','<<non_uturn_violations<<'\n'; report.flush();
            require(disconnected==0 && (!g.edge_based || violating==0),"Frozen routing audit failed");
            std::cout<<"Frozen CCH finished repeat="<<repeat<<" trips="<<d.origin.size()<<" reachable="<<reachable
                     <<" violating_trips="<<violating<<" routing="<<query_seconds<<"s audit="<<audit_seconds<<"s"<<std::endl;
        }
    }
};

int main(int argc,char** argv) {
    try {
        require(argc==11,"Usage: benchmark_turns GRAPH DEMAND SETTINGS STATE_OR_- BAN_GRAPH OUTPUT FEATURES COEFFICIENTS REPEATS SUMMARY");
        Graph graph(argv[1]); Demand demand(argv[2]); Settings settings(argv[3]);
        std::vector<double> states;
        if (std::string(argv[4])!="-") states=load_vector<double>(argv[4]);
        auto from=load_vector<unsigned>(std::string(argv[5])+"/turn_from.bin");
        auto to=load_vector<unsigned>(std::string(argv[5])+"/turn_to.bin");
        auto masks=load_vector<unsigned char>(std::string(argv[5])+"/turn_mask.bin");
        require(from.size()==to.size() && from.size()==masks.size(),"Misaligned audit restrictions");
        Bans bans; bans.reserve(from.size());
        for (size_t i=0;i<from.size();++i) bans[(uint64_t(from[i])<<32)|to[i]]|=masks[i];
        auto coefficients=load_vector<double>(argv[8]),features=load_vector<double>(argv[7]);
        auto started=Clock::now();
        FrozenBenchmark benchmark(graph,demand,settings,coefficients,features);
        double construction=seconds(started);
        std::ofstream summary(argv[10]);
        summary<<"{\"cch_construction_seconds\":"<<construction<<",\"edge_based\":"<<(graph.edge_based ? "true" : "false")<<"}\n";
        benchmark.benchmark(states,bans,argv[6],std::stoul(argv[9]));
        return 0;
    } catch (const std::exception& error) { std::cerr<<error.what()<<std::endl; return 1; }
}
