# Important note
The processing stages depend on PDF libraries that are only available through Ubuntu shell scripts and accessed in Python via the subprocess library. These libraries are not provided on Euler, and I could not find a workaround to make them available there. Existing Python PDF-to-text libraries were tested but did not meet the required quality standards. For now, I therefore suggest treating these stages as “locally runnable only.” In practice, this should not be a major limitation: the zone assignment and SBB network construction are expected to remain stable over time, so once the inputs are finalized, it should not be necessary to re-run these stages for every pipeline execution. Simply copying the prepared input files will be sufficient.

# Input files and folder structure
Folder path: ch_data/pipeline/pt_pricing. 

Most of the files are published by PT operators on the [Alliance Swiss Pass website](https://www.allianceswisspass.ch/de/tarife-vorschriften/uebersicht). However, in some cases, the information provided is not sufficient to create the input. A solution was to use the archive built by Sebastian Hörl and Joe Molloy in 2018 when they worked on the [ch-pt-pricing library](https://github.com/joemolloy/ch-pt-pricing/tree/main/ch_pt_utils) back in 2018. These data sets are available in the shared IVT servers (let's hope no one gets rid of them...) at /nas/ivtmatsim/pt_data.

### output
This subfolder contains the results of the processing stages. They are ready to be used within eqasim-java.

`data.pt_pricing.pt_pricing` reads its inputs from `pt_pricing_inputs_path` (relative to `data_path`, by default `pt_pricing/output`). Set it to `pt_pricing_new` for the inputs that the Swiss PT explorer completed with the French networks, the Haute-Savoie fare grids (`cars_region_74/`) and the fares by distance. When the folder has `gtfs_zones.csv.orig`, the stage copies that original file: the completed `gtfs_zones.csv` has the French rows and located stops of the explorer's feed, and the stage writes them again for `data.gtfs.cleaned`. `pricingDescription.xml` is copied as it is: the stage writes its French networks and `<odFares>` again, and keeps its `<distanceFare>` elements. The Léman Pass table is read from `pt_pricing_lemanpass_path`, by default the same folder.

### T601
The T601_f.pdf file is the French version of the T601 tarif document from [[Alliance Swiss Pass](https://www.allianceswisspass.ch/de/tarife-vorschriften/uebersicht)]. This document provides the main pricing algorithm used, among others, by SBB.

### T603
This document, also from [Alliance Swiss Pass](https://www.allianceswisspass.ch/de/tarife-vorschriften/uebersicht)], is the reference for finding out which distance is charged by SBB for each origin-destination pair, as it often doesn't exactly correspond to the "real" network distance. Two versions are necessary here:
- the 2025 release (T603_2025.pdf) only contains the most important distances in the SBB network (pages 16 to 24).
- the 20218 release (T603_2018.pdf) however contains all "distance triangles" that are required to reconstruct the graph representing the SBB network and the priced distances (pages 20 to 63).

### T651
Each local PT operator publishes one PDF that contains two major pieces of information:
- the pricing rules applied in the local network
- the "stops registry" which is often a table mapping each PT stop name with the zone(s) it belongs to in the local network. Sometimes the registry is missing and only a map of the local network is provided.

For Mobilis (operating in the Canton Vaud), the T651 PDF document only contains a network map, but Martin Repoux from TL shared an excel file (flph_Liste des arrêts Mobilis _dès le 15.12.2024 modif dès le 01.06.2025.xlsx) that can be used as a stop registry. Myriam Bris, from TPG (operating in Geneva), also shared a csv file mapping TPG stop names with their GTFS id. This csv was used to simplify the cleaning process for the TPG (Unireso) stops. 

Otherwise, most of the PDFs were extracted from [Alliance Swiss Pass](https://www.allianceswisspass.ch/de/tarife-vorschriften/uebersicht/Tarife-der-Verbuende). Some exploration of the individual websites might be required to find the appropriate documents.

The canton of Zurich has released an online map of the cantonal PT zones at [Geo ZH](https://geo.zh.ch/maps?x=2682588&y=1253620&scale=269371&basemap=arelkbackgroundzh). This map, downloaded as a shp file  in ch_data/pipeline/pt_pricing/t651/ZVVzonenplan/Tarifzonen_des_offentlichen_Verkehrs_-OGD/ZVV_TARIFZONEN_F.shp. Thus, the canton of Zurich (and the canton of Geneva because it is one single zone), are the only two cantons whose division into PT zones is sure. For the other cantons/authorities, uncertainties remain because of the unaccuracy of the PDF data extraction and cleaning phase, which often relies on manually adding or reassigning stops.

If necessary, I can add more information about the stages leading from the raw PDFs to the final gtfs_zones.csv file.



# Zone polygons (data.pt_pricing.zones)
No official map of the zones exists for most fare networks. The stage `data.pt_pricing.zones` rebuilds one polygon per zone of each network from the municipalities of `tarifverbundkarte.geojson` ([SBB open data: Tarifverbundkarte](https://data.sbb.ch/explore/dataset/tarifverbundkarte/information/)), the networks they belong to, and the zones of the stops (`gtfs_zones.csv` of `data.pt_pricing.pt_pricing`, located with the stops of `data.gtfs.cleaned`):
- a municipality belongs to the zone of at least 90 % of its stops; otherwise it is split by nearest stop (Bern, Lausanne...);
- a municipality whose stops are all on a zone border (Wichtrach: Libero 626 and 710) is split between these zones;
- a municipality without stops takes the zone of the neighbour with which it shares the longest border.

The French zones of Unireso come from `unireso_france_zones.csv` (insee, commune, zone, optionally network) and the commune outlines of `communes_france.gpkg` (insee, name, geometry). A commune listed in several zones is split by its nearest stops.

The French zones only come from that list: a Swiss stop given one of them is not counted for its municipality. `gtfs_zones.csv` gave Unireso zone 230 to the stops of Collonges VS, named like Collonges in the Ain; `uniresoFR.assign_zones_to_gtfs` now leaves out the stops inside the Swiss cantons, so regenerated inputs no longer have them.

The stage returns a GeoDataFrame (network, zone, geometry, municipalities, name; EPSG:2056) and writes `pt_zones.gpkg` and an interactive map, `pt_zones.html`, in its cache folder. The map has one layer per network on an Esri background (Z-Pass layers hidden at first), a layer of the places in several regional networks (dashed outline), and a layer of the stops at zone or network borders (white dots, with all their zones on click). A click anywhere lists every zone of every network at that place, including the hidden layers, and outlines them. The input files are set by `pt_zones_municipalities_file`, `pt_zones_foreign_communes_file` and `pt_zones_foreign_zones_file` (relative to `data_path`, by default in `pt_pricing/`). `synthesis.population.models.subscription_zones` uses these polygons, for the zones of the homes and destinations and of the ride tracks (`utils/gtfs_router/tracks.py`).

# Files passed to MATSim (data.pt_pricing.pt_pricing)
The stage `data.pt_pricing.pt_pricing` returns `(SBB_all_distances.csv, gtfs_zones.csv, pricingDescription.xml, {name: Léman Pass table})`. The MATSim preparation copies these files next to the config. `matsim.config.tools.PT_PRICING_FILES` lists them with their parameters in the `ptPricing` module (formerly `ptZones`; `matsim.config.tools.read_config` renames it in older configs):

| Parameter | File |
| --- | --- |
| `ptZonesFilePath` | `gtfs_zones.csv`: the zones of the stops. The stage adds a row for each feed stop that Python and Java would not find by its id or its station, with the zones of its station (`pt_pricing_rekey_stops`, default `always`; existing rows are kept). This includes the SNCF ids of stations (`StopPoint:OCETrain:::TER-85171421` is Lancy-Bachet, `8517142`). It also adds the feed stops in the French communes of Unireso, with the zone of their commune. |
| `sbbDistancesPath` | `SBB_all_distances.csv` |
| `pricingDescriptionPath` | `pricingDescription.xml` |
| `lemanPassProductsPath` | `lemanpass_products.csv` |
| `lemanPassStationsPath` | `lemanpass_stations.csv` |
| `odStopsPath` | `od_stops.csv`: the label of each stop of the lines priced by origin and destination (header only without the fare grids) |
| `odFaresPath` | `od_fares.csv`: the fare class of each pair of labels of those lines |
| `ptRoutesPath` | `pt_routes.csv`: the name, mode and agency of each route of the feed (`utils.gtfs_router.feed.route_table`), which `<operatorFare>` and `<distanceFare>` match. The transit lines of the MATSim schedule have the `route_id` as their id. |

The Léman Pass tables hold the single tickets only; subscriptions are not passed to MATSim. They come from the tpg fare table (`tpg_<date>_Fare-system_Geneva.xlsx` in `pt_pricing_lemanpass_path`, by default `pt_pricing_inputs_path`). Without that table they are written with their header only, which means no Léman Pass. They are UTF-8, comma-separated CSV files with a header.

- `lemanpass_products.csv`: one row per product (trip type of the fare table), 1,102 in the 2025 table.
  - `product_id`, and `label`, the trip type, for reading only.
  - `pieces`, `end_a`, `end_b` and `cover`: lists of places separated by `|`. A place is `station:<name>` (a station of `lemanpass_stations.csv`) or `zone:<number>` (a Unireso zone, as in `gtfs_zones.csv`). `pieces` are the pieces of the product. `end_a` and `end_b` are the places its two ends hold, with the stations inside its zones already listed. `cover` is only filled for a product made of zones only (`Zone 10 + Zone 230`): every place it covers.
  - The price in CHF for each traveller and class: `adult_2`, `adult_1`, `child_2`, `child_1` (6-15), `youth_2`, `youth_1` (16-25), `reduced_2` and `reduced_1` (with the half-fare card; only 30 products have it). A price is empty when the table has none; when it has two, only the lower is kept.
- `lemanpass_stations.csv`: one row per rail stop of a Léman Pass station: `stop_id` (the GTFS and transit schedule id), `station`, `zone` (its Unireso zone) and `country` (`FR` or `SW`).

A journey needs the Léman Pass only if one of its places is abroad: a station with country `FR`, or a zone other than 10.

How a journey is matched (as in `utils/gtfs_router/lemanpass.py`):

1. **Train part.** It runs from the first to the last rail ride that starts and ends at a stop of `lemanpass_stations.csv`.
2. **First and last places.**
   - With a train part, the first places are its boarding station plus the Unireso zones of the rides before it. The last places are its alighting station plus the zones of the rides after it.
   - With buses and trams only, they are the zones of the first and last stops (the lowest zone for a stop on a border).
3. **Abroad.** The journey needs the Léman Pass only if one of these places, or a zone it crosses, is abroad.
4. **Fitting products.** A product fits when both of these hold:
   - The zones of the rides inside the train part are `piece`s. With buses and trams only, every zone of the rides must be a `piece`.
   - `end_a` holds the first places and `end_b` the last ones, or the reverse; or its `cover` holds all of them.
5. **Price.** The cheapest fitting product counts, over the traveller's columns: `adult`, plus `child` from 6 to 15, `youth` from 16 to 25 and `reduced` with the half-fare card, in the traveller's class. A single ticket covers the train part and the Unireso rides right before and after it. It is kept when it is cheaper than the usual tickets for those rides. With the Léman Pass, Unireso only sells Zone 10 tickets: a usual way of paying that has a Unireso ticket with another zone (abroad) is dropped, even when it is cheaper. It is kept only if no Léman Pass ticket fits the journey. The Java model applies the same rule.

# French local networks (data.pt_pricing.french_networks)
`data.pt_pricing.pt_pricing` adds the French local networks to `gtfs_zones.csv` and `pricingDescription.xml`, so that they are priced as the Swiss zone networks, in Python and in eqasim-java. Each network of `FRENCH_NETWORKS` is defined in `data/pt_pricing/french_networks.py` by:

- the agencies of the feed that operate it;
- the fare zone of each commune it serves, by INSEE code (outlines from `pt_zones_foreign_communes_file`);
- the zone of the stops of an agency in no listed commune;
- its prices in CHF by number of zones: full, and for some ages (`AgePrices`, optionally only on the tickets within some zones).

Only the stops served by its agencies get its zones: a Léman Express ride to Thonon-les-Bains is not a STAR'T ticket. The new rows have a `network priority` of 3, above the other zone networks (2) and the Z-Pass (1). The column is optional: Python (`Pricing._read_zones`) and Java (`ZonalReader`) use the usual priorities without it. A ride whose stops are all in two networks goes to the one of the highest priority. A STAR'T bus in Thonon, whose stops are also in Unireso zone 300 abroad, is therefore priced by STAR'T. A journey with a Léman Express train stays with Unireso and the Léman Pass, the only network common to all its rides.

In `pricingDescription.xml`, a French network has a full price list and price lists by age, but no half-fare list, so the half-fare card never applies:

```xml
<priceListByZone halbtax="false" prices="1.11, 2.03"/>
<priceListByZone age_range="6_15" prices="1.02, 1.85"/>
<priceListByZone age_range="65_150" prices="1.02, 1.85" zones="A, B"/>
```

A list with `age_range` is used for the travellers of those ages, instead of the full and half-fare lists. With `zones`, it is only used when all the zones of the ticket are among them. Children under 6 travel free, as everywhere.

| Network | Agencies | Zones | 1 zone | 2 zones | Reduced: 1 zone | Reduced: 2 zones |
| --- | --- | --- | --- | --- | --- | --- |
| `StartEvad` | STAR'T (`THONON:Network:1:LOC`), EVA'D (`EVAD`) | A, B (STAR'T, by commune), EVAD (every EVA'D stop) | 1.11 | 2.03 | 1.02 | 1.85 |
| `TAC` | TAC Mobilités (`1`) | 210, 230 (the Unireso zone of the commune) | 1.60 | 2.35 | | |
| `Arvi` | Arvi Mobilités (`TMBB`, with its Les Carroz - Flaine lines) | Arvi | 1.11 | | | |
| `ProximiTi` | ProximiTi (`1_m10`) | ProximiTi | 1.60 | | | |
| `SIBRA` | SIBRA (`SIBRA`) | SIBRA | 1.88 | | | |
| `CarsRegionAin` | Cars Région Ain (`CARSxREGIONxAIN:Network:1:LOC`) | Ain | 2.16 | | | |
| `MobiVals` | Mobi'Vals (`MOBIVALS:Network:1:LOC`) | MobiVals | 1.03 | | 0.00 (6 to 11) | |
| `PaysDeGex` | tpg (`881`) and TPN (`738`) at their stops in zones 240 and 250 | 240, 250 (the Unireso zone of the commune) | 1.50 | | 1.22 (6 to 15) | |

`StartEvad`: the reduced fares are for ages 6 to 15 in both networks, and for 65 or more in STAR'T only (zones A and B). STAR'T zone A: Allinges, Anthy-sur-Léman, Armoy, Cervens, Draillant, Lyaud, Margencel, Orcier, Perrignier, Sciez and Thonon-les-Bains, and the STAR'T stop in Évian-les-Bains. Zone B: Ballaison, Brenthonne, Bons-en-Chablais, Chens-sur-Léman, Douvaine, Excenevex, Fessy, Loisin, Lully, Massongy, Messery, Nernier, Veigy-Foncenex and Yvoire, Annemasse, Machilly, Saint-Cergues and Ville-la-Grand, and the STAR'T stop in Cranves-Sales. Prices converted from 1.20 EUR, 2.20 EUR, 1.10 EUR and 2.00 EUR.

`TAC`: the same prices for all ages from 6, converted from 1.70 EUR and 2.50 EUR. `Arvi`, `ProximiTi` and `SIBRA`: one price for all ages from 6 and all their trips, converted from 1.20 EUR, 1.70 EUR and 2.00 EUR. The Les Carroz - Flaine lines of Arvi are assumed to cost the same (no price published). `CarsRegionAin`: one flat fare on the A lines (2.30 EUR from March 2026); its express X lines have the TER fares (below). `MobiVals`: 1.10 EUR, free under 12. `PaysDeGex`: a trip within France 1.60 EUR, youth 1.30 EUR; a trip into Geneva is a Léman Pass ticket, since its rides have stops outside this network. Zone 210 + 10 (Geneva) is a Léman Pass ticket: the TAC stops are all in France.

The stops of two operators of a network at the same place (the same name within 50 m: EVA'D and STAR'T in Thonon) get the zones of both, for the transfers. A ride of a French network is priced with the fewest zones that hold one zone of each of its stops (`smallest_zone_cover` in Python, `smallestZoneCover` in Java), so an EVA'D bus from Évian to Thonon is one zone, EVAD. A journey with an EVA'D ride and a STAR'T ride is one ticket of two zones, A and EVAD.

A journey whose tickets are all of the French networks is priced by them, never by a Léman Pass ticket.

`pt_zones_foreign_zones_file` (`unireso_france_zones.csv`) also lists the communes of Annemasse Agglo and around in zone 210: Bonne, Bossey, Contamine-sur-Arve, Cranves-Sales, Étrembières, Juvigny, Saint-Cergues, Vétraz-Monthoux and Ville-la-Grand (added in November 2026).

The Swiss feed also has copies of these networks and of Mobi'Vals (`87_BUT`, `87_EVA`, `87_TAC`, `87_SIB`, `87_RDT`). `data.gtfs.cleaned` removes them when the French feeds have the networks (`gtfs_replaced_agencies`), with the stops that only they serve. It then removes the other rides published twice on the scenario day (`gtfs.drop_duplicate_trips`): two trips of two agencies with first and last stops within 300 m, their times within 3 minutes and at most 3 stops more or fewer. It keeps the train if only one is typed as a train; of two trains, the Swiss feed's (as `drop_duplicate_sncf_trips`); otherwise the French feed's. The times are compared as written: Europe/Paris, Europe/Zurich and Europe/Berlin have the same time all year.

A train can also be published in part by one feed and whole by the other: the Swiss feed has the TER Bellegarde - Lyon that the SNCF feed runs from Genève, the Léman Express Annecy - Annemasse that it runs on to Coppet, and the Mont-Blanc Express from Vallorcine that it runs from Saint-Gervais. `gtfs.drop_contained_trips` removes the shorter copy on the scenario day: a train whose stations (station codes) are, in order, consecutive stations of a longer train of the other feed (an agency of another timezone), with at least 3 stations and the times within 3 minutes. The longer train is kept, since it also serves the stations the other does not.

The two feeds name some stations differently ("Cluses (Haute-Savoie)" and "Cluses", "Pringy (Haute-Savoie)" and "Pringy"). `gtfs.unify_station_names` gives each station listed by both feeds (the same station code, stations within 1 km) one name: that of the Swiss feed for a station in Switzerland (UIC country 85), that of the French feed elsewhere, as the fare table of the Léman Pass writes them. What matches stops by name then sees one station: the stations of the Léman Pass, and the stop places of the TER stretches of the French line subscriptions (`pricing.stop_places`: the stops of one name within 300 m of each other). The stop ids do not change, and `bridge_cross_source_stations` still links the platforms of the two feeds.

# Fares by origin and destination, and by distance
These fares are read by `utils.gtfs_router.pricing` and by eqasim-java (`OdFares`, `DistanceFares`, `OperatorFares` in `ch_cmdp.mode_choice.costs.pt`), with `od_stops.csv`, `od_fares.csv` and `pt_routes.csv`. Java measures a ride with the distance of its MATSim route, where Python follows the tracks (the kilometre posts for the tariff factors): their prices by distance can differ a little. Without `pt_routes.csv`, Java uses no fares by operator or by distance; without the two tables of origins and destinations, it prices those lines with its usual rules.

- **Cars Région Haute-Savoie and line 271** (`data/pt_pricing/haute_savoie.py`, `utils/gtfs_router/od_fares.py`). The lines Y02, Y21, Y22, Y51, Y62, Y63, 272, 274 and 271 have a fare grid of their towns. The lines Y03, Y04, Y13, Y81 to Y86 and Y91 to Y94 have one price. The stage writes their fare classes to `pricingDescription.xml` (`<odFares>`, one per line). It writes the class of each pair of town labels to `od_fares.csv` and the label of each feed stop to `od_stops.csv`. These come from `cars_region_74/od_grid.csv` and `od_prices_271.csv` in the inputs folder, which `scripts/extract_cars_region_74.py` of the Swiss PT explorer reads from the fare sheets. Each ride is its own ticket, with no half fare and no 1st class. Consecutive rides on the same line make one ticket. Without the grids, these lines are priced as usual.
- **TER and cars Région Express** (`utils/gtfs_router/distance_fares.py`). Two `<distanceFare>` elements of `pricingDescription.xml` price the TER trains and the X coaches with all their stops in France by distance: a + b km (+ c km²). They are fitted by `scripts/fit_ter_prices.py` of the Swiss PT explorer and copied as they are.
- **Swiss operators with a tariff factor** (`<operatorFare>`, `Pricing.tariff_factor`). The Swiss tariff counts more tariff km than real km on the mountain and narrow-gauge lines. Each `<operatorFare>` gives the tariff km per km of an operator, or of one of its lines: RhB, MGB, MOB, Regionalps, some PostAuto and BLS lines... The fares are fitted by `scripts/fit_operator_fares.py` of the Swiss PT explorer and copied as they are. A ride of these operators in no fare network is priced on the SBB distance tariff (bands, minimum, rounding, half fare) for its km times its factor, instead of the default price by distance. With rides on the SBB, such rides make one ticket on the sum of their tariff km. The first `<operatorFare>` that matches applies (`<appliesTo agencies=... routes=...>`), so the lines come before their operator. The distance of a train ride is that of the kilometre posts of the SBB rail lines (`tracks.ride_m`): the drawn lines of the metre gauge are simplified and shorter (Klosters - Davos: 17.5 km by the posts, 12.9 drawn).

Some zones are valid for subscriptions only (`pricing.SUBSCRIPTION_ONLY`): the Berner Oberland in Libero (zones 800 and above) and the Franches-Montagnes in Onde Verte (zone 42). A single ticket for a ride there is priced by distance, but subscriptions still cover them. Python caps a journey at 120 CHF, or 60 CHF with the half fare (`pricing.PRICE_CAP`). Java still caps at 60 and 35 CHF.

# Stops in the area of the Swiss fares
The half-fare card only holds on tickets with a stop in the area of the Swiss fares, and the GA only on the part of a ride in it. `data.pt_pricing.pt_pricing` locates every feed stop with `data.spatial.swiss_border`, plus Liechtenstein and the enclaves of Büsingen and Campione from the same boundaries file, and writes `true` or `false` in the `in switzerland` column of `gtfs_zones.csv`. A stop abroad in a zone of a Swiss network is in the area too (TNW 14: Basel EuroAirport; Ostwind around Schaffhausen and Konstanz; A-Welle in Waldshut; Arcobaleno in Luino and Ponte Tresa), unless it also has a zone of a French network or a Unireso zone in France (`unireso_france_zones.csv`): Saint-Julien, douane (Unireso 10 and 230) stays abroad. The lines on which the GA holds abroad without a Swiss zone (towards Landeck, Mals, Tirano, Chiavenna, Domodossola or Aosta) are not handled yet. A feed stop without zones gets a row of its own. Python (`Pricing.is_swiss_stop`) and Java (`ZonalRegistry.isInSwitzerland`) read it. Only for inputs without the column do they still guess from the stop id.
