# Map of the PT subscriptions

`analysis.pt.subscriptions.subscriptions_map` writes `subscriptions_map.html`, one
self-contained page in the stage folder and in `output_path`. It shows what the PT
subscriptions of the agents cover. Its look follows the PT dashboard
([comparisons.md](comparisons.md)): the swisstopo grey map with a background-opacity
control, and a side panel.

Run it by adding the stage to `run:` in the configuration:

```yaml
run:
  - analysis.pt.subscriptions.subscriptions_map
```

## Inputs

| Population | Stage | Content |
| --- | --- | --- |
| France | `data.external_population.subscription_zones` | Network of the EDGT model, zones and lines found from the commute ([subscription_zones.md](../../data/external_population/subscription_zones.md)) |
| Switzerland | `synthesis.population.models.subscription_zones` | Verbundabos and Léman Pass, zones found from the commute ([subscription_zones.md](../../synthesis/population/models/subscription_zones.md)) |

The commute destinations come from the French activities and from
`synthesis.population.spatial.primary.locations`.

The geometries are read from the following sources:

- **Zones** come from `data.pt_pricing.zones`. A zone without a polygon, such as the
  zones of the French urban networks or Cars Région Ain, is drawn as the area within
  1 km of its stops, a plausible distance to reach a stop. These zones have a dashed outline. The stops come from
  `gtfs_zones.csv` of `data.pt_pricing.pt_pricing`.
- **Lines** are drawn through their stops, not along the track:
  - A Haute-Savoie line of `od_stops.csv` goes through its stops, ordered from one end
    by the nearest stop, and runs from the first held label to the last.
  - A TER or cars Région Express stretch goes through its stops (GTFS stop ids) in the
    order written. The tables, tooltips and agent cards show the readable names of
    `subscription_lines_names`.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `subscriptions_map_french` | `true` | Include the French subscribers |
| `subscriptions_map_swiss` | `true` | Include the Swiss Verbundabos |
| `subscriptions_map_agents` | `120000` | Maximum number of agents on the page. Beyond it, a random sample is drawn in each population and weighted back. |
| `subscriptions_map_tpg_file` | `pt_reference_data/tp_2024-subscriptions_Municipalities.xlsx` | Holders counted by tpg by commune and age band, relative to `data_path`, for the Geneva tab. Leave it empty to remove the tab. |
| `subscriptions_map_mobilis_file` | `pt_reference_data/Ventes-2024_Reporting_MNC_anonymisé.xlsx` | Mobilis tickets sold, one row per ticket, relative to `data_path`, for the Vaud tab. Leave it empty to remove the tab. |
| `subscriptions_map_sbb_year` | `2024` | Year of the SBB subscriptions (`pt_reference_data/verbunde.csv` and `generalabo-halbtax-mit-bevolkerungsdaten.csv`) for the Switzerland tab. Set it to `0` to remove the tab. |

## Page

- **Filters:** population, network (EDGT network, Verbundabo or Léman Pass: the French
  `combined` and `ter` holders given a Léman Pass are counted under Léman Pass, and their card
  shows the declared network), method,
  purpose, and the fare network held. The page opens on the French
  subscribers.
- **Zones:** shaded by the number of holders in the selection.
- **Lines:** width scaled to the number of holders.
- **Homes:** coloured by network.
- **Clicks:**
  - Click a home to see what that agent holds: its zones and lines in red, and its
    commute destination as a black ring.
  - Click a zone or line, on the map or in the tables, to keep only its holders.
- **Tables:** holders by network and method, with the share holding nothing,
  plus the zones and lines most held.

The counts are agents of the synthetic population, which is the scenario sample, not
real holders.

## Comparison tabs

With the Swiss population included, the page has one tab for each reference source that is
configured. Each tab compares two counts by spatial unit and, where the source has ages,
by age band:

- **Model:** the Swiss agents of `synthesis.population.models.subscription_zones` whose
  home lies in the unit, scaled up by `1 / input_downsampling`. Units are matched by
  polygon, not by `home_municipality_id`, which matched only about 560 agents of the
  canton of Geneva in the 5% scenario.
- **Reference:** tpg, Mobilis or SBB, as described below.

The code is in `analysis/pt/subscriptions/comparisons.py`. All tabs have these controls:

- **Subscription:** the type compared. Some types exist on one side only.
- **Tickets** and **Count:** which durations are added, and how. See
  [Counting the durations](#counting-the-durations).
- **Customers:** the age segments of the source.
- **Map shows:** model / reference, the difference in holders per 100 inhabitants, or each
  source's holders per 100 inhabitants on a shared scale.

Click a unit to see it alone in the tiles and by age. Tables with many units list the 300
units with the most holders, and the map shows all of them.

### Counting the durations

The model gives who holds a subscription on a typical day. A sum of annual, monthly and
weekly holders counts everyone who held one at some time in the year, so a person with
two monthly tickets counts as much as an annual holder. The tabs therefore offer two
counts:

- **Average day** (the default): each ticket is weighted by the share of the year it is
  valid.
  - For tpg, which gives holders, the weights are 1 (annual), 1/12 (monthly) and 1/52
    (weekly), assuming one ticket per holder.
  - For Mobilis, which gives each ticket with its validity dates, the weight is the
    number of days valid divided by 365.25.
- **Sum:** the counts of the source added up as they are.

Untick the monthly and weekly durations to compare with annual subscriptions only.

In the Mobilis sales of 2024, these average-day stocks match the tickets actually valid
on a given date: 138,000 from the validity days, and 136,000 counted on
15 December 2024. A sum of tickets gives 659,000.

### Geneva vs tpg

This tab covers the 45 communes of the canton of Geneva:

- tpg counts holders in 2024 by commune of residence and 5-year age band.
- The communes of tpg are matched by name with the BFS municipalities 66xx of
  `data.spatial.municipalities`. "Genève (Ville)" matches "Genève", and "Carouge" matches
  "Carouge (GE)". The stage stops if a commune has no match.
- The age bands are read from `ageMIN` and `ageMAX`, because Excel turned the label
  "10-14" into a date.

| Type | tpg | Model |
| --- | --- | --- |
| Unireso | `TG` | Verbundabo (`pt_subscription` 2 or 4) of the Unireso network |
| Léman Pass | `LP` | Verbundabo replaced by a Léman Pass for a commute into its area abroad |
| Unireso + Léman Pass | `TG` + `LP` | both: does not depend on how the commutes were routed |
| GA | `SD` (Service Direct) | GA (`pt_subscription` 1) |
| Local France | `L` | not in the Swiss model |
| Other Verbundabo | not counted | Verbundabo of another network, or with no network found |

Service Direct counts only the GAs sold by tpg, so its ratio to the GAs of the model is
not a check of GA ownership.

### Vaud vs Mobilis

This tab covers the postal codes of `data.spatial.postal_codes` whose representative
point lies in the canton of Vaud. The Mobilis file has one row per ticket sold in 2024,
across all of Vaud, not only Lausanne:

- Only the postal code, age, product, validity dates and after-sales columns are read.
  The addresses stay in the file.
- Tickets bought by residents abroad are left out. So are full refunds, cancellations
  and refunds of blocked cards, which are replaced by another ticket.
- A partial refund ends the validity of its ticket on the refund date.
- Buyers outside the postal codes of Vaud are left out; the log gives their share.
- Durations: `annual` (including the school annual subscriptions), `monthly`, and
  `other` (school half-year subscriptions and the FlexiAbo of 104 travel days).
- The age bands follow the Mobilis prices: children 6–15, youth 16–24, adults 25–64 and
  seniors 65+.

Model: a Verbundabo with `subscription_operator` Mobilis. The file has no inhabitants,
so per 100 inhabitants uses the agents on both sides.

### Switzerland vs SBB

This tab uses all the postal codes, with no age bands. SBB gives the GA, the half-fare
card and the annual Verbund subscriptions of the chosen year by postal code, read as in
`data.pt_subscriptions.sbb`. Inhabitants come from the last year that counts them
(2022).

| Type | SBB | Model |
| --- | --- | --- |
| GA | `GA_AG` | `pt_subscription` 1 |
| Half-fare card | `HTA_ADT_meta-prezzo_HFT` | `pt_subscription` 3 or 4 |
| Verbundabo, all networks | all networks of `verbunde.csv` | `pt_subscription` 2 or 4 |
| Verbundabo: network | that network | Verbundabo of the matching `subscription_operator` (Léman Pass: `subscription_product`) |

SBB counts only annual Verbund subscriptions, and its Mobilis total of 89,800 for 2024
matches the annual tickets of the Mobilis sales. The model does not distinguish annual
from monthly subscriptions, so a model / SBB ratio above 1 is expected for the Verbunds.
On an average day, monthly tickets add about 0.55 valid subscriptions per annual one
for Mobilis, and 0.71 in the TNW report.
