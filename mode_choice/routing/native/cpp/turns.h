#pragma once
#include "graph.h"

namespace native_routing {
struct ForbiddenTurn { unsigned from,to; unsigned char mask; };

inline void prepare_turn_graph(Graph& graph,const std::string& directory) {
    auto started=Clock::now();
    auto from=load_vector<unsigned>(directory+"/turn_from.bin");
    auto to=load_vector<unsigned>(directory+"/turn_to.bin");
    auto masks=load_vector<unsigned char>(directory+"/turn_mask.bin");
    require(from.size()==to.size() && from.size()==masks.size(),"Misaligned forbidden turn arrays");
    std::vector<ForbiddenTurn> bans;
    bans.reserve(from.size());
    for (size_t i=0;i<from.size();++i) {
        require(from[i]<graph.tail.size() && to[i]<graph.tail.size() && masks[i]>0 && masks[i]<=3,
                "Invalid forbidden turn indices");
        require(graph.head[from[i]]==graph.tail[to[i]],"Forbidden turn links are not adjacent");
        bans.push_back({from[i],to[i],masks[i]});
    }
    std::sort(bans.begin(),bans.end(),[](const ForbiddenTurn& a,const ForbiddenTurn& b) {
        return a.from<b.from || (a.from==b.from && a.to<b.to);
    });
    size_t merged=0;
    for (auto ban:bans) {
        if (merged && bans[merged-1].from==ban.from && bans[merged-1].to==ban.to) bans[merged-1].mask|=ban.mask;
        else bans[merged++]=ban;
    }
    bans.resize(merged);
    unsigned nodes=1+std::max(*std::max_element(graph.tail.begin(),graph.tail.end()),
                             *std::max_element(graph.head.begin(),graph.head.end()));
    std::vector<uint64_t> first(nodes+1,0);
    for (unsigned node:graph.tail) ++first[node+1];
    for (unsigned node=1;node<=nodes;++node) first[node]+=first[node-1];
    auto position=first;
    std::vector<unsigned> outgoing(graph.tail.size());
    for (size_t a=0;a<graph.tail.size();++a) outgoing[position[graph.tail[a]]++]=a;
    // Consecutive outgoing IDs are sorted, so bans merge in linear time per source.
    size_t cursor=0;
    for (size_t a=0;a<graph.tail.size();++a) {
        while (cursor<bans.size() && bans[cursor].from<a) ++cursor;
        size_t ban=cursor;
        for (uint64_t q=first[graph.head[a]];q<first[graph.head[a]+1];++q) {
            unsigned b=outgoing[q];
            while (ban<bans.size() && bans[ban].from==a && bans[ban].to<b) ++ban;
            unsigned forbidden=(ban<bans.size() && bans[ban].from==a && bans[ban].to==b) ? bans[ban].mask : 0;
            unsigned mask=graph.allowed[a]&graph.allowed[b]&~forbidden;
            if (mask) {
                graph.turn_tail.push_back(a); graph.turn_head.push_back(b); graph.turn_allowed.push_back(mask);
            }
        }
    }
    require(graph.turn_tail.size()<invalid_id,"Too many native turn transitions for uint32 arc IDs");
    save_vector(directory+"/routing_tail.bin",graph.turn_tail);
    save_vector(directory+"/routing_head.bin",graph.turn_head);
    save_vector(directory+"/routing_allowed.bin",graph.turn_allowed);
    std::ofstream summary(directory+"/routing_topology.json");
    summary<<"{\"schema_version\":1,\"edge_based\":true,\"states\":"<<graph.tail.size()
           <<",\"transitions\":"<<graph.turn_tail.size()<<",\"forbidden_pairs\":"<<bans.size()
           <<",\"seconds\":"<<seconds(started)<<"}\n";
    std::cout<<"Native turn topology states="<<graph.tail.size()<<" transitions="<<graph.turn_tail.size()
             <<" forbidden_pairs="<<bans.size()<<" preparation="<<seconds(started)<<"s"<<std::endl;
}
}
