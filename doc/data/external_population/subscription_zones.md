# Subscriptions of the French population

`data.external_population.subscription_zones` finds what the PT subscriptions of the
French population cover. The French export (eqasim-france, EDGT 74 model) gives each
subscriber a network (`pt_subscription_network`) and who pays for it
(`pt_subscription_funding`: `self`, `free` or `employer`), but not the zones, lines or
stations. `data.external_population.read_outputs` keeps both columns. The method is in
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
   the zones along their commute. `combined` holders whose destination is in
   Switzerland are handled the same way, and get a Léman Pass subscription when their
   commute goes into the Léman Pass area abroad.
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
4. Without a commute, or when the commute uses none of these families, the
   subscription is that of the nearest stop of the family within 2 km of home
   (`home_stop`), else of the destination (`destination_stop`). This gives the stop's
   zone, or its whole Haute-Savoie line. A `ter` subscription needs its two stations:
   those nearest to home and destination, each within 5 km (`stations`).
5. A subscription that still holds nothing copies the zones and lines of the nearest
   holder of the same network within 10 km whose subscription holds some (`neighbour`).
   That holder's subscription can't itself be a copy or a Léman Pass, since a Léman Pass
   depends on its holder's commute to Switzerland. Without such a neighbour, the
   subscription stays empty (`none`).

   | Option | Default | Meaning |
   | --- | --- | --- |
   | `french_subscriptions_neighbour_m` | `10000` | Search distance in metres; `0` turns the copies off |
   | `french_subscriptions_neighbour_commuters` | `true` | Also copy for subscribers with a commute; `false` limits it to those without one |

## Output

One row per French subscriber, also written to `french_subscriptions.csv`:

| Column | Content |
| --- | --- |
| `network`, `funding` | As in the export |
| `purpose` | `education`, `work` or `none` |
| `method` | `own_route`, `home_stop`, `destination_stop`, `stations`, `neighbour`, `none`, or a method of `verbund_zones` |
| `subscription_zones` | Zone subscriptions, `StartEvad:A,B;Unireso:210` |
| `subscription_lines` | Line subscriptions, `TER:Annemasse\|Reignier\|La Roche-sur-Foron;Y02:TANINGES\|ANNEMASSE;Y81:*` |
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
  its stretch.

eqasim-java ignores these lines and fares, as it ignores their single tickets.

The funding is not used for prices yet. In France, an employer pays at least half of
an employee's subscription.
