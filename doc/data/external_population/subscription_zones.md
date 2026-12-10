# Subscriptions of the French population

`data.external_population.subscription_zones` finds what the PT subscriptions of the
French population cover. The French export (eqasim-france, EDGT 74 model) gives each
subscriber a network (`pt_subscription_network`), but not the zones, lines or
stations. `data.external_population.read_outputs` keeps that column. The method is in
`utils/gtfs_router/french_subscriptions.py`. The routing is the same as for the Swiss
Verbundabos ([subscription_zones.md](../../synthesis/population/models/subscription_zones.md)),
with the same options (`subscription_zones_date`, `subscription_zones_departure`, ...).

## Networks of the EDGT

| Value | Survey answer |
| --- | --- |
| `urban` | One of the urban networks of the survey area (TAC, BUT/STAR'T... for Annemasse; SIBRA... for Annecy) |
| `departmental_coach` | The coaches of the Ain or of Haute-Savoie |
| `ter` | TER |
| `unireso` | TPG or TPN (Unireso) |
| `combined` | A subscription for at least two networks. For holders working or studying in Switzerland, eqasim-france calibrates it on the share of the Léman Pass. |
| `other` | Other |

## Method

1. The commute goes from home to the first place of education of the plan, else its
   first workplace. In the French export, `grandgeneveFR_commutes.gpkg` only has the
   work commutes, so the activities are used instead: 90% of the subscribers under 18
   have an education activity.
2. `unireso` holders get Unireso zones as Swiss Verbundabos do (`verbund.verbund_zones`):
   the zones along their commute. Only the Unireso zones are used to place them, so a
   commute that leaves Unireso (Thonon - Lausanne) gives the Unireso zones up to the
   exit, never Mobilis zones; a holder living and working outside Unireso gets nothing
   here. `combined` holders whose destination is in Switzerland are handled the same
   way, with every network, and get a Léman Pass subscription when their commute goes
   into the Léman Pass area abroad. `ter` holders going to Switzerland get a Léman Pass
   the same way: the survey may predate the Léman Pass (2019). When their commute does
   not go into its area, they go on as the other `ter` holders.
3. The other subscribers have their commute routed. Each ride is put in a family:
   - `coach`: a Haute-Savoie line priced by origin and destination, the cars Région
     Express, or Cars Région Ain;
   - `ter`: a TER train in France, priced by distance;
   - `urban`: a French local network (StartEvad, TAC, Arvi, ProximiTi, SIBRA, MobiVals,
     PaysDeGex);
   - `unireso`;
   - `other`: another fare network.

   The subscription covers the rides of the families of its network:

   | Network | Families |
   | --- | --- |
   | `urban` | urban |
   | `departmental_coach` | coach |
   | `ter` | ter |
   | `combined` (not to Switzerland) | urban, coach, ter, unireso |
   | `other` | all |

   When the commute uses none of these families, the next steps are tried in order.
4. **PT trips of the plan** (`plan_trips`): the trips of the agent's plan made by PT
   (an activity whose following mode is `pt`, to the next activity) are routed, leaving
   at the end of that activity. The subscription holds the zones and lines of all their
   rides of the families.
5. **Routing on the declared network** (`network_route`): the commute, or else the PT
   trips of the plan, routed on the vehicles of the families only. The agent declares
   this network, so the route that uses it is the likely one. A trip may be ridden when
   its route has a line of `od_fares` or a fare by distance of the family, or when its
   stops are in zones of the family. Walking to a stop is still limited to 800 m, so a
   home far from these vehicles finds no journey here.
6. **Park and ride** (`park_and_ride`): for a `ter` subscription, the commute, else the
   PT trips of the plan, routed on the trains, reaching the stations within 20 km of the
   origin at 40 km/h (by car or local PT) and the destination within 5 km of the last
   station at 15 km/h (bike or local PT). The router picks the most convenient station,
   which need not be the nearest one. Both distances are at most half the distance
   between origin and destination, so that the journey does not drive to a station next
   to the destination.
7. **Nearest stop**: the nearest stop of the family within 2 km of home (`home_stop`),
   else of the destination (`destination_stop`). This gives the stop's zone, or its
   whole Haute-Savoie line.
8. **Another subscriber** of the same network, whose subscription holds zones or lines
   found by itself (never a copy, never a Léman Pass, since a Léman Pass depends on its
   holder's commute to Switzerland):
   - a `ter` subscriber takes the stretch most held among the TER subscriptions found by
     routing (steps 3 to 6) that start at the station nearest its home, at any distance,
     else that go through it (`home_station`);
   - a subscriber with a destination first copies the subscriber living nearest to it,
     within 10 km, among those whose destination is within 5 km of its own
     (`neighbour_commute`): the same commute, hence the same zones or line;
   - else it looks at the nearest other subscriber living within 10 km, and only that
     one (`neighbour`). If that subscriber holds nothing (or a Léman Pass), or nobody
     lives within 10 km, the subscription stays empty (`none`): it does not look further.

   | Option | Default | Meaning |
   | --- | --- | --- |
   | `french_subscriptions_neighbour_m` | `10000` | Search distance in metres; `0` turns the copies off |
   | `french_subscriptions_neighbour_commuters` | `true` | Also copy for subscribers with a commute; `false` limits it to those without one |
9. A subscription with more than `subscription_zones_all_zones_above` (10) zones of one
   zone network gets all the zones of that network, as for the Swiss Verbundabos. The
   line subscriptions are not changed.
10. A subscription found by steps 7 or 8 that holds only networks of a single zone
    (SIBRA, Arvi, ProximiTi, MobiVals) is the whole network whatever the commute: its
    method becomes `single_zone`.

## Output

One row per French subscriber, also written to `french_subscriptions.csv`:

| Column | Content |
| --- | --- |
| `network` | As in the export |
| `purpose` | `education`, `work` or `none` |
| `method` | `own_route`, `plan_trips`, `network_route`, `park_and_ride`, `home_stop`, `destination_stop`, `home_station`, `neighbour_commute`, `neighbour`, `single_zone`, `none`, or a method of `verbund_zones` |
| `subscription_zones` | Zone subscriptions, `StartEvad:A,B;Unireso:210` |
| `subscription_lines` | Line subscriptions, `TER:<stop id>\|<stop id>;Y02:TANINGES\|ANNEMASSE;Y81:*`: the stretches of a fare by distance hold GTFS stop ids |
| `subscription_lines_names` | The same with readable names, for people: `TER:Annemasse\|Reignier;CarsRegionExpress:Mairie (Thoiry)\|Porte de France` |
| `subscription_product` | The network, or `Léman Pass` |
| `lemanpass`, `lemanpass_annual_chf` | The Léman Pass subscription and its annual price |

`synthesis.prepared.population` gives `subscription_zones` to the French agents, so
they reach MATSim in `RegionalSubscriptionProducts` as for the Swiss agents. Set
`use_external_subscription_zones: false` to leave them out.

`subscription_lines` is only read by Python (`utils.gtfs_router.pricing`:
`Traveller.line_subscriptions`, `parse_line_subscriptions`):

- A line of `od_fares` covers the rides of that line whose boarding and alighting
  labels it holds.
- A fare by distance covers the rides with that fare whose first and last stops are on
  its stretch. The stretch holds stop places (`pricing.stop_places`): the stops of one
  name linked by steps of at most 300 m (the platforms of a station, the two sides of a
  road) are one place, written as their smallest GTFS stop id. A ride from another
  platform of a held station is covered, but a stop of the same name in another town
  is not.

Before, the stretches held stop names, and the Cars Région Express feed names many stops
"Mairie", "Centre" or "Poste" without their town: a subscription holding the Mairie of
Thoiry also covered a ride from the Mairie of Martignat. In `subscription_lines_names`,
a name used by several places gets the commune of the stop, from
`pt_zones_foreign_communes_file`.

`subscription_lines` is written to the MATSim population as the person attribute `LineSubscriptionProducts`, which eqasim-java reads as Python does (`LineSubscription`): a ride is free when its line is held with its boarding and alighting labels, or, for the TER and cars Région Express, when its first and last stops are places of the stretch. Java finds the place of a stop on the stops of the MATSim schedule (`StopPlaces`, as `pricing.stop_places`).
