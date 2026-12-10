# GA ownership by postcode and Junior travelcards

The subscription model uses SBB postcode ranks for adult GA ownership and distinguishes children's GA and Junior cards by default. To disable these two features, add this setting under the existing `config` block.

```yaml
    use_sbb_ga_rank_and_junior_split: false
```

Run `synthesis.population.models.subscriptions` to inspect the assigned products or `matsim.simulation.prepare` to use them in a prepared scenario.

## Accessibility predictors

The youth and adult subscription models and the driving-licence model use one
numeric accessibility predictor: `A=0`, `B=1`, `C=2`, `D=3`, and `None=4`.
Missing or unrecognized classes receive code 4. The tree models can split this
ordered feature at different thresholds; no monotonic constraint is imposed.
Car ownership retains its full categorical feature.

Both subscription models also use the STATPOP count of people living within
2.5 km of home, transformed as `log1p(population_density)`. The weighted MZ 2015
weekday sample determines how this feature affects each fare category.

Model outputs keep the original `ovgk` labels, including residents bypassing
prediction with home-only plans. The numeric model matrices are separate from
the returned population. Downstream mode choice encodes these labels as
0/1/2/3/4; it must not receive the old subscription model's binary 0/1 values.

## Swiss residents aged 16 and over

The model ranks home postcodes by their 2015 SBB GA ownership percentage. Higher rates get higher ranks. Ties receive their average rank. Flagged and missing rates are excluded. The weighted MZ subscription model learns the association between rank and individual ownership alongside its existing predictors. A common shift in the predicted GA log odds keeps the country's expected number of adult GA holders equal to the original model. The realised count can vary with the person-level draw.

For residents without a usable postcode rank, the model uses the original probabilities. For all other residents, the relative probabilities of the four alternatives to GA are preserved. The stage log reports postcode coverage and the expected adult GA count before and after the adjustment.

## Children aged 6–15

Children keep the existing draw for the pooled GA/Junior subscription. Within that group the model samples GA only, Junior only, or both. It estimates those proportions nationally from MZ 2015 weekday respondents aged 6–15, using the person weight `WP` and valid yes/no responses for both products (`f41610a` and `f41610f`). This split uses its own seeded draw.

Use the boolean person attributes `has_ga` and `has_junior` for ownership analysis. A child can have both. Routing and pricing continue to read `pt_subscription`, where either product gives code 1 (written as `subscriptions="GA"` in the MATSim person attributes). Children under six and residents held out of modelling with home-only plans have both flags set to false. Imported agents without an ownership estimate have neither flag in the XML.

## Counting fare-network and point-to-point pass holders

The subscriptions stage fits a direct ownership model to the MZ 2015
Verbundabo and Streckenabo questions. Ownership applies throughout the week,
so the model uses respondents from all seven diary days. It distinguishes any fare-network
pass (including people who also have a route pass), point-to-point pass only,
and neither product. The model includes people who also
report GA, Junior or Half Fare. It excludes respondents whose answers leave
their product group unknown. It fits separate survey-weighted CatBoost models
for ages 6–15 and 16+, with depth 5 and 700 iterations.

The predictors include canton, municipality type, household income and size, home PT quality and density,
and the longer of the usual work and school commutes. For a missing usual
address, the model uses the diary distance for that purpose. Synthetic residents
use their assigned work and school locations. The stage makes a separate seeded
product draw for each resident, available with either setting of
`use_sbb_ga_rank_and_junior_split`.

For residents aged 16 and over, the ownership model also uses the person's
driving licence and the number of household cars per household member aged 18
or over. The car count is capped at three in both the survey and the synthetic
population. The model learns these relationships from MZ 2015. Its estimates
reflect ownership patterns at that time and can miss subsequent changes in
pass availability or take-up.

Within each age group, the model also compares the municipality's weighted
share reporting a network pass with the share predicted for those same survey
respondents. It combines the local observation with the equivalent of 50
respondents at the modelled share. The weight of the local observation is the
effective sample size, calculated as the squared sum of survey weights divided
by the sum of squared weights. The ratio between the resulting odds and the
original odds adjusts each synthetic resident's network-pass probability.
This allows ownership to move up or down in well-sampled municipalities.
Small samples yield smaller adjustments. A municipality with no usable
observations in an age group uses the individual model alone.

| What to count | Assigned holders in the population | Expected count from the subscriptions stage |
| --- | --- | --- |
| Any fare-network pass | Sum `has_fare_network_pass` | Sum `fare_network_pass_probability` |
| Point-to-point pass only | Count `has_regional_or_route & ~has_fare_network_pass` | Sum `regional_or_route_probability - fare_network_pass_probability` |
| Either product | Sum `has_regional_or_route` | Sum `regional_or_route_probability` |

The stage sets the four fields to zero or false for children under six and
residents bypassing prediction with home-only plans. MATSim exports the two
boolean flags for modelled residents. For a Mobilis sales comparison, use the
fare-network column and remember that a Vaud resident can own a pass from
another network.

## Subscription code used for fares

The same stage independently predicts `pt_subscription`, one fare category per
person, using weekday respondents. Mode choice and routing use this code when pricing a trip. MATSim writes
it as the `subscriptions` person attribute.

| Code | MATSim value | Fare treatment |
| --- | --- | --- |
| 0 | `none` | Ordinary fare |
| 1 | `GA` | GA, including the pooled Junior-card category for children |
| 2 | `VA` | Regional fare treatment |
| 3 | `HT` | Half Fare |
| 4 | `VA+HT` | Regional fare treatment and Half Fare |

For example, a child can have `has_fare_network_pass=True` and route with code
1. Codes 2 and 4 also pool point-to-point and fare-network passes. Use the
ownership columns above when reporting holders. Regional zone assignment and
trip pricing continue to use the fare code. The two draws can differ for an
individual.

## Inputs

The enabled option reads these existing files relative to `data_path`.

- `pt_reference_data/generalabo-halbtax-mit-bevolkerungsdaten.csv` supplies the 2015 SBB postcode rates and suppression flags.
- `microcensus/haushalte.csv` supplies the respondent's home postcode (`W_PLZ`) by household number (`HHNR`).
- `microcensus/zielpersonen.csv` supplies weekday child ownership and survey weights.
- `spatial/postal_codes/AMTOVZ_ZIP.shp` and its companion files locate modelled home coordinates in postcode polygons.
