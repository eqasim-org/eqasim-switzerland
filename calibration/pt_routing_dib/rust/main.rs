//! Persistent calibration worker: production snapshot, new immutable costs per candidate.
use anyhow::{Context, Result, ensure};
use multimodal_matsim_router::{cost::{Costs, CostModel, ModeTransfer, SearchOptions},
    coordinate_index::CoordinateIndex, coordinate_routing::{self, Policy, Request},
    model::Timetable, routing::Leg, weighted::{ResultJourney, Workspace}};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{cell::RefCell, collections::{BTreeMap, BTreeSet}, io::{self, BufRead}, path::PathBuf, time::Instant};
thread_local! { static WORKSPACE: RefCell<Workspace> = RefCell::default(); }
// Build script points this module at the selected Rust repository's snapshot reader.
include!(concat!(env!("OUT_DIR"), "/snapshot_module.rs"));

#[derive(Deserialize)]
struct Profile { stops: Vec<u32>, arrivals: Vec<f64>, departures: Vec<f64>, distances: Vec<f64> }
#[derive(Deserialize)]
struct Trip { profile: usize, departure: f64 }
#[derive(Deserialize)]
struct Metadata { access: Vec<f64>, egress: Vec<f64>, radius: f64, extension: f64, speed: f64,
    direct_factor: f64, walk_factor: f64, transfer_walk_margin: f64, max_boardings: usize,
    transfer_min: f64, transfer_max: Option<f64>,
    max_duration: f64, policy: Policy, search: SearchOptions, profiles: Vec<Profile>, trips: Vec<Trip> }
#[derive(Deserialize)]
struct Observation { request_index: usize, origin_x: f64, origin_y: f64,
    destination_x: f64, destination_y: f64, departure_time: f64 }
#[derive(Deserialize)]
struct Command { parameters: BTreeMap<String,f64>, output: PathBuf }
#[derive(Serialize, Default)]
struct Metrics { request_index: usize, success: bool, route_distance_m: f64,
    in_vehicle_time_s: f64, in_vehicle_rail_s: f64, in_vehicle_bus_s: f64,
    in_vehicle_tram_s: f64, in_vehicle_other_s: f64,
    access_distance_m: f64, egress_distance_m: f64, walk_time_s: f64, wait_time_s: f64,
    total_time_s: f64, transfers: usize, rail_transfers: usize, intermodal_transfers: usize,
    other_transfers: usize, used_rail: usize, used_bus: usize, used_tram: usize, used_other: usize }

fn metrics(t: &Timetable, meta: &Metadata, q: &Observation, journey: Option<ResultJourney>) -> Result<Metrics> {
    let mut m = Metrics { request_index: q.request_index, ..Default::default() };
    let Some(j) = journey else { return Ok(m); };
    m.success = j.journey.boardings > 0;
    if !m.success { return Ok(m); }
    let a = &t.stops[j.access.stop as usize];
    let e = &t.stops[j.egress.stop as usize];
    m.access_distance_m = (a.x-q.origin_x).hypot(a.y-q.origin_y)*meta.walk_factor;
    m.egress_distance_m = (e.x-q.destination_x).hypot(e.y-q.destination_y)*meta.walk_factor;
    m.walk_time_s = (j.access.duration as f64 + j.egress.duration as f64) / 1000.;
    m.route_distance_m = m.access_distance_m + m.egress_distance_m;
    m.total_time_s = j.journey.arrival as f64/1000. - q.departure_time;
    let mut ready = q.departure_time + j.access.duration as f64/1000.;
    let mut previous: Option<&str> = None;
    for (i, leg) in j.journey.legs.iter().enumerate() {
        match leg {
            Leg::Walk { from, to, departure, arrival } => {
                let margin = if previous.is_some() && j.journey.legs[i+1..].iter().any(|l| matches!(l, Leg::Transit {..})) {
                    meta.transfer_walk_margin } else {0.};
                let seconds = ((*arrival as f64-*departure as f64)/1000.-margin).max(0.);
                m.walk_time_s += seconds;
                let a=&t.stops[*from as usize];
                let b=&t.stops[*to as usize];
                m.route_distance_m += (a.x-b.x).hypot(a.y-b.y)*meta.walk_factor;
                ready = *arrival as f64/1000.;
            },
            Leg::Transit { trip, from, to, departure, arrival } => {
                let mode = t.trips[*trip as usize].mode.as_str();
                let trip_meta = &meta.trips[*trip as usize];
                let profile = &meta.profiles[trip_meta.profile];
                let start = profile.stops.iter().enumerate().position(|(k, stop)| stop==from &&
                    ((trip_meta.departure+profile.departures[k])*1000.-*departure as f64).abs()<2.)
                    .context("cannot align snapshot boarding stop")?;
                let end = (start+1..profile.stops.len()).find(|&k| profile.stops[k]==*to &&
                    ((trip_meta.departure+profile.arrivals[k])*1000.-*arrival as f64).abs()<2.)
                    .context("cannot align snapshot alighting stop")?;
                m.route_distance_m += profile.distances[end]-profile.distances[start];
                // Boarding time follows the production adapter (vehicle arrival, including dwell).
                let boarding = (trip_meta.departure+profile.arrivals[start]).max(ready);
                let in_vehicle = (*arrival as f64/1000. - boarding).max(0.);
                m.in_vehicle_time_s += in_vehicle;
                match mode { "rail"=>m.in_vehicle_rail_s+=in_vehicle, "bus"=>m.in_vehicle_bus_s+=in_vehicle,
                    "tram"|"subway"=>m.in_vehicle_tram_s+=in_vehicle, _=>m.in_vehicle_other_s+=in_vehicle }
                m.wait_time_s += (boarding-ready).max(0.);
                match mode { "rail"=>m.used_rail=1, "bus"=>m.used_bus=1,
                    "tram"|"subway"=>m.used_tram=1, _=>m.used_other=1 }
                if let Some(prior) = previous {
                    m.transfers+=1;
                    if prior=="rail" && mode=="rail" { m.rail_transfers+=1; }
                    else if prior=="rail" || mode=="rail" { m.intermodal_transfers+=1; }
                    else { m.other_transfers+=1; }
                }
                previous=Some(mode);
                ready=*arrival as f64/1000.;
            }
        }
    }
    Ok(m)
}

fn write(path: &std::path::Path, value: &impl Serialize) -> Result<()> {
    let temp=path.with_extension("tmp");
    serde_json::to_writer(std::fs::File::create(&temp)?, value)?;
    std::fs::rename(temp,path)?;
    Ok(())
}
fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let root=PathBuf::from(&args[1]);
    let threads: usize=args[2].parse()?;
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global()?;
    let t=snapshot::read(root.join("timetable.bin").to_str().context("non-UTF8 cache path")?)?;
    let meta: Metadata=serde_json::from_reader(std::fs::File::open(root.join("metadata.json"))?)?;
    ensure!(meta.trips.len()==t.trips.len(), "snapshot trip metadata differs");
    let requests: Vec<Observation>=serde_json::from_reader(std::fs::File::open(root.join("requests.json"))?)?;
    let index=CoordinateIndex::new(&t,meta.access.clone(),meta.egress.clone())?;
    let modes: BTreeSet<_>=t.trips.iter().map(|trip|trip.mode.clone()).collect();
    let floor: BTreeMap<String,f64>=serde_json::from_reader(std::fs::File::open(root.join("cost_floor.json"))?)?;
    let started=Instant::now();
    let template=CostModel::with_search_options(&t,&costs(&floor,&modes,&meta),meta.search)?;
    write(&root.join("ready.json"), &serde_json::json!({"backend":"rust", "requests":requests.len(),"exact":true,
        "threads":rayon::current_num_threads(),"shared_index_seconds":started.elapsed().as_secs_f64(),
        "shared_index":template.index_summary(),"shared_cost_bounds":cfg!(shared_cost_bounds)}))?;
    for line in io::stdin().lock().lines() {
        let command: Command=serde_json::from_str(&line?)?;
        let evaluated=Instant::now();
        let mut compile_seconds=0.;
        let mut routing_seconds=0.;
        let mut worker_counts=vec![0_usize;threads];
        let result=(|| -> Result<Vec<Metrics>> {
            let p=&command.parameters;
            let compiled=Instant::now();
            #[cfg(shared_cost_bounds)]
            let model=template.with_costs_using_lower_bounds(&costs(p,&modes,&meta))?;
            #[cfg(not(shared_cost_bounds))]
            let model=CostModel::with_search_options(&t,&costs(p,&modes,&meta),meta.search)?;
            compile_seconds=compiled.elapsed().as_secs_f64();
            let routed=Instant::now();
            let rows: Vec<Result<(usize, Metrics)>>=requests.par_iter().with_max_len(1).map(|q| WORKSPACE.with(|workspace| {
                let request=Request {origin:[q.origin_x,q.origin_y],destination:[q.destination_x,q.destination_y],
                    departure:multimodal_matsim_router::time::seconds(q.departure_time)?,max_boardings:meta.max_boardings,
                    max_duration:multimodal_matsim_router::time::seconds(meta.max_duration)?,radius:meta.radius,
                    extension:meta.extension,speed:meta.speed,walk_per_second:p["walk"]/3600.,direct_factor:meta.direct_factor};
                let result=coordinate_routing::route(&t,&index,&model,&request,meta.policy,&mut workspace.borrow_mut())?;
                Ok((rayon::current_thread_index().unwrap(),metrics(&t,&meta,q,result.journey)?))
            })).collect();
            routing_seconds=routed.elapsed().as_secs_f64();
            let mut results=Vec::with_capacity(rows.len());
            for row in rows { let (worker,metrics)=row?; worker_counts[worker]+=1; results.push(metrics); }
            Ok(results)
        })();
        #[cfg(workspace_memory)]
        let memory=rayon::broadcast(|_| WORKSPACE.with(|w| w.borrow().memory_usage()));
        #[cfg(not(workspace_memory))]
        let memory: Vec<usize>=Vec::new();
        let status=std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let rss_kib=status.lines().find(|line| line.starts_with("VmRSS:"))
            .and_then(|line|line.split_whitespace().nth(1)).and_then(|v|v.parse::<u64>().ok());
        let peak_rss_kib=status.lines().find(|line| line.starts_with("VmHWM:"))
            .and_then(|line|line.split_whitespace().nth(1)).and_then(|v|v.parse::<u64>().ok());
        match result { Ok(results)=>write(&command.output,&serde_json::json!({"results":results,"diagnostics":{
            "threads":threads,"queries_by_worker":worker_counts,"coefficient_seconds":compile_seconds,
            "routing_seconds":routing_seconds,"worker_seconds":evaluated.elapsed().as_secs_f64(),
            "workspace_memory":memory,"rss_kib":rss_kib,"peak_rss_kib":peak_rss_kib}}))?,
            Err(error)=>write(&command.output,&serde_json::json!({"error":format!("{error:#}")}))? }
    }
    Ok(())
}

fn costs(p: &BTreeMap<String,f64>, modes: &BTreeSet<String>, meta: &Metadata) -> Costs {
    let mut costs=Costs {walk_per_hour:p["walk"],wait_per_hour:p["wait"],other_per_hour:p["other"],
        transfer_min:meta.transfer_min,transfer_max:meta.transfer_max.unwrap_or(f64::INFINITY),..Default::default()};
    for mode in modes {
        let cost=match mode.as_str() {"rail"=>1.,"bus"=>p["bus"],"tram"|"subway"=>p["tram"],_=>p["other"]};
        costs.modes_per_hour.insert(mode.clone(),cost);
        for to in modes { costs.mode_transfers.push(ModeTransfer {from:mode.clone(),to:to.clone(),cost:p[
            if mode=="rail" && to=="rail" {"transfer_rail"} else if mode=="rail" || to=="rail" {
                "transfer_intermodal"} else {"transfer_other"}]}); }
    }
    costs
}
