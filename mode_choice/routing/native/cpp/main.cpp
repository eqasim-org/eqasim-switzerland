#include "assignment.h"
#include "turns.h"

int main(int argc, char** argv) {
    using namespace native_routing;
    try {
        if (argc==3 && std::string(argv[1])=="prepare") {
            Graph graph(argv[2],false);
            auto latitude=load_vector<float>(std::string(argv[2])+"/latitude.bin");
            auto longitude=load_vector<float>(std::string(argv[2])+"/longitude.bin");
            require(latitude.size()==longitude.size() && !latitude.empty(), "Invalid native coordinates");
            for (size_t a=0;a<graph.tail.size();++a) require(graph.tail[a]<latitude.size() && graph.head[a]<latitude.size(), "Invalid native graph node");
            if (graph.edge_based) {
                prepare_turn_graph(graph,argv[2]);
                std::vector<float> lat(graph.tail.size()),lon(graph.tail.size());
                for (size_t a=0;a<lat.size();++a) {
                    lat[a]=.5*(latitude[graph.tail[a]]+latitude[graph.head[a]]);
                    lon[a]=.5*(longitude[graph.tail[a]]+longitude[graph.head[a]]);
                }
                latitude.swap(lat); longitude.swap(lon);
            }
            auto start=Clock::now();
            auto order=compute_nested_node_dissection_order_using_inertial_flow(latitude.size(),graph.routing_tail(),graph.routing_head(),latitude,longitude);
            save_vector(std::string(argv[2])+"/order.bin",order);
            std::cout << "nodes=" << order.size() << " arcs=" << graph.routing_tail().size()
                      << " edge_based="<<graph.edge_based<<" ordering=" << seconds(start) << "s\n";
        } else if (argc==6 && std::string(argv[1])=="assign") {
            Graph graph(argv[2]); Demand demand(argv[3]); Settings settings(argv[5]);
            Assignment assignment(graph,demand,settings,argv[3],argv[4]);
            assignment.run();
        } else if (argc==8 && std::string(argv[1])=="refresh") {
            Graph graph(argv[2]); Demand demand(argv[3]); Settings settings(argv[5]);
            demand.weight=load_vector<double>(argv[7]);
            require(demand.weight.size()==demand.origin.size(), "Misaligned probability weights");
            for (double w : demand.weight) require(std::isfinite(w) && w>=0, "Invalid probability weight");
            Assignment assignment(graph,demand,settings,argv[3],argv[4],argv[6]);
            assignment.run();
        } else throw std::runtime_error("Usage: road_assignment prepare GRAPH | assign GRAPH DEMAND OUTPUT SETTINGS | refresh GRAPH DEMAND OUTPUT SETTINGS STATE WEIGHTS");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Native CCH error: " << error.what() << std::endl;
        return 1;
    }
}
