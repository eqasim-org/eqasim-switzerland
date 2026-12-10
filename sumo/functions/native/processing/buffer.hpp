#pragma once
#include "io.hpp"

// Coarse assignment-area clipping: only directed endpoint-node membership matters.
// The final regional cutter remains responsible for exact boundary geometry.
namespace sumo_native {
namespace buffered {
struct Link {
    std::string from, to;
    double cost, fx, fy, tx, ty;
    bool car, truck;
};
inline double real(const std::shared_ptr<arrow::RecordBatch> &batch, const char *name, int64_t row) {
    auto array = batch->GetColumnByName(name);
    if (!array || array->type_id() != arrow::Type::DOUBLE || array->IsNull(row))
        throw std::runtime_error(std::string("Missing numeric column: ") + name);
    double value = static_cast<arrow::DoubleArray &>(*array).Value(row);
    if (!std::isfinite(value))
        throw std::runtime_error(std::string("Nonfinite column: ") + name);
    return value;
}
inline int64_t integer(const std::shared_ptr<arrow::RecordBatch> &batch, const char *name, int64_t row) {
    auto array = batch->GetColumnByName(name);
    if (!array || array->type_id() != arrow::Type::INT64 || array->IsNull(row))
        throw std::runtime_error(std::string("Missing integer column: ") + name);
    return static_cast<arrow::Int64Array &>(*array).Value(row);
}
struct Network {
    std::vector<Link> links;
    std::unordered_map<std::string, int32_t> lookup;
    explicit Network(const std::string &path) {
        IpcInput input(path);
        for (int b = 0; b < input.reader->num_record_batches(); ++b) {
            auto batch = take(input.reader->ReadRecordBatch(b));
            for (int64_t r = 0; r < batch->num_rows(); ++r) {
                if (links.size() >= static_cast<size_t>(std::numeric_limits<int32_t>::max()))
                    throw std::runtime_error("Too many road links for int32 itinerary index");
                auto id = std::string(string_at(batch->GetColumnByName("link_id"), r));
                if (!lookup.emplace(id, links.size()).second)
                    throw std::runtime_error("Duplicate road link: " + id);
                double length = real(batch, "length", r), speed = real(batch, "freespeed", r);
                if (length <= 0 || speed <= 0)
                    throw std::runtime_error("Invalid length/speed for road link: " + id);
                links.push_back({std::string(string_at(batch->GetColumnByName("from_node"), r)),
                                 std::string(string_at(batch->GetColumnByName("to_node"), r)),
                                 length / speed,
                                 real(batch,"from_x",r), real(batch,"from_y",r),
                                 real(batch,"to_x",r), real(batch,"to_y",r),
                                 integer(batch,"car_allowed",r) != 0,
                                 integer(batch,"truck_allowed",r) != 0});
            }
        }
    }
};
inline std::vector<int32_t> itinerary(std::string_view payload, std::string mode, const Network &net) {
    auto root = Json(payload).object_values();
    if (numeric(root.at("version")) != 1)
        throw std::runtime_error("Unsupported saved itinerary version");
    if (mode.size() > 5 && mode.substr(mode.size()-5) == "_loop")
        mode.resize(mode.size()-5);
    bool truck = mode == "truck" || mode == "lcv" || mode == "delivery";
    std::map<std::string,std::string_view> leg;
    int count = 0;
    for (auto value : Json(root.at("parts")).array_values()) {
        auto part = Json(value).object_values();
        if (Json(part.at("kind")).string_value() == "leg") {
            leg = part;
            ++count;
        }
    }
    if (count != 1 || Json(leg.at("mode")).string_value() != (truck ? "truck" : "car"))
        throw std::runtime_error("Expected one matching car/truck network leg");
    auto route = Json(leg.at("route")).object_values();
    if (Json(route.at("type")).string_value() != "links")
        throw std::runtime_error("Expected an explicit link itinerary");
    std::vector<std::string> ids;
    for (auto value : Json(route.at("links")).array_values())
        ids.push_back(Json(value).string_value());
    auto optional_id = [&](const char *key) {
        auto it = route.find(key);
        return it == route.end() || it->second == "null" ? std::string() : Json(it->second).string_value();
    };
    auto start = optional_id("startLinkId"), end = optional_id("endLinkId");
    if (!start.empty() && (ids.empty() || ids.front() != start))
        ids.insert(ids.begin(), start);
    if (!end.empty() && (ids.empty() || ids.back() != end))
        ids.push_back(end);
    if (ids.empty())
        throw std::runtime_error("Empty road itinerary");
    std::vector<int32_t> path;
    for (const auto &id : ids) {
        auto found = net.lookup.find(id);
        if (found == net.lookup.end())
            throw std::runtime_error("Unknown itinerary link: " + id);
        int32_t e = found->second;
        const auto &link = net.links[e];
        if (!(truck ? link.truck : link.car))
            throw std::runtime_error("Forbidden itinerary link: " + id);
        if (!path.empty() && net.links[path.back()].to != link.from)
            throw std::runtime_error("Disconnected directed itinerary at link: " + id);
        path.push_back(e);
    }
    return path;
}
inline double fraction(const Link &link, double x, double y) {
    double dx = link.tx-link.fx, dy = link.ty-link.fy, squared = dx*dx+dy*dy;
    return squared == 0 ? 0 : std::clamp(((x-link.fx)*dx+(y-link.fy)*dy)/squared, 0., 1.);
}
template <class Cost>
inline int64_t batch_rows(int64_t available, const Options &options, Cost cost) {
    int64_t rows=0, bytes=0, limit=std::min(options.batch,available);
    while (rows<limit) {
        int64_t next=cost(rows);
        if (rows && next>options.bytes-bytes) break;
        bytes+=next; ++rows;
        if (bytes>=options.bytes) break;
    }
    return rows; // A single unusually long itinerary is always admitted.
}
struct Indexed {
    std::vector<int32_t> edges;
    double lower, upper, travel;
};
} // namespace buffered

inline void buffer_index(const Options &options) {
    using namespace buffered;
    Network net(options.at("links"));
    IpcInput input(options.at("input"));
    auto schema = arrow::schema({arrow::field("id",arrow::utf8()),
        arrow::field("edges",arrow::list(arrow::int32())),
        arrow::field("lower",arrow::float64()), arrow::field("upper",arrow::float64()),
        arrow::field("travel_time",arrow::float64())});
    IpcOutput output(options.at("output"),schema);
    int64_t processed = 0;
    for (int b = 0; b < input.reader->num_record_batches(); ++b) {
        auto source = take(input.reader->ReadRecordBatch(b));
        for (int64_t offset = 0; offset < source->num_rows();) {
            int64_t size=batch_rows(source->num_rows()-offset,options,[&](int64_t r) {
                return string_at(source->GetColumnByName("route"),offset+r).size();
            });
            auto batch = source->Slice(offset,size);
            offset+=size;
            std::vector<Indexed> rows(batch->num_rows());
            parallel(rows.size(), options.threads, [&](size_t r) {
                std::string id(string_at(batch->GetColumnByName("id"),r));
                try {
                    auto &row = rows[r];
                    row.edges = itinerary(string_at(batch->GetColumnByName("route"),r),
                                          std::string(string_at(batch->GetColumnByName("mode"),r)),net);
                    row.lower = fraction(net.links[row.edges.front()], real(batch,"origin_x",r),real(batch,"origin_y",r));
                    row.upper = fraction(net.links[row.edges.back()], real(batch,"destination_x",r),real(batch,"destination_y",r));
                    if (row.edges.size() == 1 && row.upper <= row.lower) {
                        row.lower = 0; row.upper = 1;
                    }
                    row.travel = real(batch,"travel_time",r);
                    if (row.travel < 0) throw std::runtime_error("Negative routed travel time");
                } catch (const std::exception &error) {
                    throw std::runtime_error("Cannot index SUMO trip " + id + ": " + error.what());
                }
            });
            auto values = std::make_shared<arrow::Int32Builder>();
            arrow::ListBuilder edges(arrow::default_memory_pool(),values);
            std::vector<std::string> ids;
            std::vector<double> lower,upper,travel;
            for (size_t r = 0; r < rows.size(); ++r) {
                ids.emplace_back(string_at(batch->GetColumnByName("id"),r));
                check(edges.Append()); check(values->AppendValues(rows[r].edges));
                lower.push_back(rows[r].lower); upper.push_back(rows[r].upper); travel.push_back(rows[r].travel);
            }
            output.write(arrow::RecordBatch::Make(schema,rows.size(),
                {strings(ids),take(edges.Finish()),doubles(lower),doubles(upper),doubles(travel)}));
            processed += rows.size();
            std::cerr << "SUMO buffered index: " << processed << " original itineraries indexed\n";
        }
    }
    output.close();
}

inline void buffer_cut(const Options &options) {
    using namespace buffered;
    Network net(options.at("links"));
    // State: 0 outside, 1 inside, 2 entry, 3 exit. Nodes on the boundary count as inside.
    IpcInput flags(options.at("states"));
    std::vector<int64_t> states;
    for (int b = 0; b < flags.reader->num_record_batches(); ++b) {
        auto batch = take(flags.reader->ReadRecordBatch(b));
        for (int64_t r=0; r<batch->num_rows(); ++r) {
            auto state = integer(batch,"state",r);
            if (state < 0 || state > 3) throw std::runtime_error("Invalid road boundary state");
            states.push_back(state);
        }
    }
    if (states.size() != net.links.size()) throw std::runtime_error("Road boundary state count mismatch");
    auto schema = arrow::schema({arrow::field("original_id",arrow::utf8()),
        arrow::field("visit",arrow::int64()),arrow::field("visits",arrow::int64()),
        arrow::field("begin",arrow::float64()),arrow::field("duration",arrow::float64()),
        arrow::field("first_link",arrow::int32()),arrow::field("last_link",arrow::int32()),
        arrow::field("change_origin",arrow::int64()),arrow::field("change_destination",arrow::int64()),
        arrow::field("unchanged",arrow::int64())});
    IpcOutput output(options.at("output"),schema);
    IpcInput input(options.at("input"));
    int64_t count=0, outside=0, clipped=0, multiple=0, unchanged=0, segments=0;
    struct Visit {int64_t first,last; double begin,end;};
    for (int b=0; b<input.reader->num_record_batches(); ++b) {
        auto source=take(input.reader->ReadRecordBatch(b));
        auto source_lists=std::dynamic_pointer_cast<arrow::ListArray>(source->GetColumnByName("edges"));
        if (!source_lists || source_lists->values()->type_id()!=arrow::Type::INT32)
            throw std::runtime_error("Expected indexed int32 itinerary lists");
        for (int64_t offset=0; offset<source->num_rows();) {
            int64_t size=batch_rows(source->num_rows()-offset,options,[&](int64_t r) {
                return source_lists->value_length(offset+r)*int64_t(sizeof(int32_t));
            });
            auto batch=source->Slice(offset,size);
            offset+=size;
            auto lists=std::static_pointer_cast<arrow::ListArray>(batch->GetColumnByName("edges"));
            auto edges=std::static_pointer_cast<arrow::Int32Array>(lists->values());
            std::vector<std::vector<Visit>> results(batch->num_rows());
            parallel(results.size(),options.threads,[&](size_t r) {
                int64_t start=lists->value_offset(r), n=lists->value_length(r);
                if (!n) throw std::runtime_error("Empty indexed itinerary");
                auto &visits=results[r];
                int64_t active=-1;
                for (int64_t i=0; i<n; ++i) {
                    auto e=edges->Value(start+i);
                    if (e<0 || static_cast<size_t>(e)>=net.links.size()) throw std::runtime_error("Invalid indexed link number");
                    int state=states[e];
                    if ((state==0 || state==2) && active>=0) {
                        visits.push_back({active,i-1,0,0}); active=-1;
                    }
                    if (state!=0 && active<0) active=i;
                    if (state==3) {visits.push_back({active,i,0,0}); active=-1;}
                }
                if (active>=0) visits.push_back({active,n-1,0,0});
                // Most routes are wholly retained or discarded: no timing pass needed.
                if (visits.empty()) return;
                double travel=real(batch,"travel_time",r);
                if (travel<0) throw std::runtime_error("Invalid indexed travel time");
                if (visits.size()==1 && visits[0].first==0 && visits[0].last==n-1) {
                    visits[0].end=travel; return;
                }
                double lower=real(batch,"lower",r), upper=real(batch,"upper",r), prefix=0;
                if (lower<0 || lower>1 || upper<0 || upper>1) throw std::runtime_error("Invalid indexed endpoint fraction");
                size_t visit=0;
                for (int64_t i=0; i<n; ++i) {
                    if (visit<visits.size() && visits[visit].first==i) visits[visit].begin=prefix;
                    auto e=edges->Value(start+i);
                    prefix+=net.links[e].cost*((i==n-1 ? upper : 1)-(i==0 ? lower : 0));
                    if (visit<visits.size() && visits[visit].last==i) visits[visit++].end=prefix;
                }
                double scale=prefix>0 ? travel/prefix : 0;
                for (auto &value : visits) {value.begin*=scale; value.end*=scale;}

            });
            std::vector<std::string> ids;
            std::vector<int64_t> number,total,change_from,change_to,full;
            std::vector<int32_t> first,last;
            std::vector<double> begin,duration;
            for (size_t r=0; r<results.size(); ++r) {
                auto &visits=results[r]; ++count;
                if (visits.empty()) {++outside; continue;}
                int64_t start=lists->value_offset(r), n=lists->value_length(r);
                bool same=visits.size()==1 && visits[0].first==0 && visits[0].last==n-1;
                if (same) ++unchanged; else ++clipped;
                if (visits.size()>1) ++multiple;
                for (size_t j=0; j<visits.size(); ++j) {
                    auto &v=visits[j];
                    ids.emplace_back(string_at(batch->GetColumnByName("id"),r));
                    number.push_back(j+1); total.push_back(visits.size());
                    begin.push_back(v.begin); duration.push_back(std::max(0.,v.end-v.begin));
                    first.push_back(edges->Value(start+v.first));last.push_back(edges->Value(start+v.last));
                    change_from.push_back(v.first!=0);change_to.push_back(v.last!=n-1);full.push_back(same);
                }
            }
            segments+=ids.size();
            output.write(arrow::RecordBatch::Make(schema,ids.size(),{strings(ids),ints64(number),ints64(total),
                doubles(begin),doubles(duration),ints32(first),ints32(last),ints64(change_from),ints64(change_to),ints64(full)}));
            std::cerr << "SUMO buffered cut: " << count << " originals; " << segments << " retained segments\n";
        }
    }
    output.close();
    write_text(options.at("report"),"{\"input\":"+std::to_string(count)+",\"output\":"+std::to_string(segments)+
        ",\"outside\":"+std::to_string(outside)+",\"clipped\":"+std::to_string(clipped)+
        ",\"multiple_visits\":"+std::to_string(multiple)+",\"unchanged\":"+std::to_string(unchanged)+"}\n");
}
} // namespace sumo_native
