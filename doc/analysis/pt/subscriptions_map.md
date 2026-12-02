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
| France | `data.external_population.subscription_zones` | Network of the EDGT model, funding, zones and lines found from the commute ([subscription_zones.md](../../data/external_population/subscription_zones.md)) |
| Switzerland | `synthesis.population.models.subscription_zones` | Verbundabos and Léman Pass, zones found from the commute ([subscription_zones.md](../../synthesis/population/models/subscription_zones.md)) |

The commute destinations come from the French activities and from
`synthesis.population.spatial.primary.locations`.

The geometries are read from the following sources:

- **Zones** come from `data.pt_pricing.zones`. A zone without a polygon, such as the
  zones of the French urban networks or Cars Région Ain, is drawn as the area within
  400 m of its stops. These zones have a dashed outline. The stops come from
  `gtfs_zones.csv` of `data.pt_pricing.pt_pricing`.
- **Lines** are drawn through their stops, not along the track:
  - A Haute-Savoie line of `od_stops.csv` goes through its stops, ordered from one end
    by the nearest stop, and runs from the first held label to the last.
  - A TER or cars Région Express stretch goes through its stops in the order written.
    A stop named "Centre" or "Mairie" is placed near the other stops of the stretch.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `subscriptions_map_french` | `true` | Include the French subscribers |
| `subscriptions_map_swiss` | `true` | Include the Swiss Verbundabos |
| `subscriptions_map_agents` | `120000` | Maximum number of agents on the page. Beyond it, a random sample is drawn in each population and weighted back. |

## Page

- **Filters:** population, network (EDGT network, Verbundabo or Léman Pass: the French
  `combined` holders given a Léman Pass are counted under Léman Pass, and their card
  shows the declared network), method,
  funding, purpose, and the fare network held. The page opens on the French
  subscribers.
- **Zones:** shaded by the number of holders in the selection.
- **Lines:** width scaled to the number of holders.
- **Homes:** coloured by network.
- **Clicks:**
  - Click a home to see what that agent holds: its zones and lines in red, and its
    commute destination as a black ring.
  - Click a zone or line, on the map or in the tables, to keep only its holders.
- **Tables:** holders by network, method and funding, with the share holding nothing,
  plus the zones and lines most held.

The counts are agents of the synthetic population, which is the scenario sample, not
real holders.
