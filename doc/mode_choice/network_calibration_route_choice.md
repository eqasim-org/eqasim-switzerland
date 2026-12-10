# Count calibration: route choice and network review

This assessment uses completed mode-choice job **23453347**, reviewed on
2026-12-03. It reads saved results only; no new routing or population simulation
was performed for this review. Earlier diagnoses refer to different demand and
target snapshots and should not be used as the current feasibility bound.

## What the completed run establishes

The final sampled choices put **73.27% of 6,487 counted links below GEH 5**;
expected flows give **73.29%**. Consequently sampling noise does not explain the
gap to 85%. The network calibration exhausted its 200-evaluation budget and did
not meet the count target. This alone does not establish optimizer convergence.

For each counted link, define a lower flow bound as its fixed background and an
upper bound as that background plus every car-available candidate trip passing
the link on its current route. The closest independently feasible flow is the
target clipped to these bounds. Compute GEH from those daily flows divided by
24, using all lanes consistently.

| Current-route diagnostic | Counted links |
| --- | ---: |
| Final sampled GEH below 5 | 4,753 |
| Failing, but individually capable of GEH below 5 | 835 |
| Insufficient maximum routed demand to reach GEH below 5 | 845 |
| Fixed background alone prevents GEH below 5 | 54 |
| Total | 6,487 |

The optimistic ceiling with these paths and this represented demand is
**86.14%**. It ignores shared-person decisions, tour continuity, cantonal shares
and ASC bounds; simultaneous attainability can be lower. Reaching 85% would
require recovering 761 of the 835 remaining individually feasible failures,
without losing links that already pass. This makes a route/network/demand audit
more promising than simply increasing the iteration budget.

The 845 deficits do **not** prove that population demand is missing. Routes may
use parallel roads, count directions or matched links may be wrong, or network
access and background demand may be incomplete. Likewise, the 54 background
excesses require checking fixed demand, its routes and count definitions: car
ASCs cannot remove fixed vehicles.

## Routing limitations verified in the current code

The native graph uses MATSim nodes and directed links. It does not encode legal
link-to-link turn transitions. Thus its paths can include movements that would
be prohibited by the detailed network's turn restrictions. Allowed vehicle
modes and directed connectivity are still enforced.

The router selects one minimum generalized-cost path for each trip, vehicle
class and departure-hour state. It does not retain a persistent choice set of
plausible paths or distribute trips probabilistically across such a set.

During network calibration, `MemoryAssignment.refresh_memory()` assigns demand
on the existing hourly state, performs one BPR/EMA time update, and routes all
candidate alternatives as probes on the updated state. This is one feedback
step, not a converged equilibrium assignment. The initial assignment has its
own iterative procedure; that does not make every later refresh converged.

The reported BPR residual is the maximum of a per-link maximum and a
flow-weighted residual. A large value can therefore reflect a single link,
including a decaying unused link. It should not be interpreted as a network-wide
weighted travel-time error. Separate maximum, flow-weighted and percentile
diagnostics, together with a route-cost relative gap, would be more informative.

## Recommended sequence of experiments

1. **Audit the residual geography and accounting.** Start with the largest
   deficits and fixed-background excesses. Inspect physical station placement,
   direction, lanes, vehicle classes, parallel links, origin/destination access
   and background duplication. Compare corridor/screenline totals to separate
   traffic misplaced between parallel roads from a corridor-wide demand deficit.
2. **Test legal turns with fixed demand.** Keep mode probabilities, departure
   times and generalized-cost parameters identical. Compare current paths with
   paths respecting known restrictions. Count illegal transitions and inspect
   affected failed stations. Include travel-time and detour checks. Restrictions
   should reflect the actual network; adding arbitrary bans to improve counts
   would obscure the cause of the error.
3. **Stabilize assignment before evaluating ASC updates.** Use a small inner
   assignment loop with a retained path/flow mixture and an explicit convergence
   check. Successive averaging or an appropriate equilibrium method is preferable
   to relying solely on smoothing times when whole paths switch between roads.
   Record convergence separately from count fit.
4. **Introduce route alternatives.** Retain a small set of plausible paths per
   trip, using several generalized-cost specifications and controlled detours.
   Start with 3–5 distinct paths as an engineering experiment, not a literature
   guarantee. Correct for shared-path overlap and fit interpretable route-choice
   parameters with priors. Retain the existing one daily car ASC per person.
5. **Validate beyond calibration stations.** Hold out spatial groups of stations
   or corridors, and check travel times, detours and screenlines. Adjacent links
   carrying essentially the same measured traffic should not create artificial
   confidence through repeated observations.

Turn restrictions are a credible source of local errors, especially near ramps,
junctions and shortcuts. Their net impact on GEH is unknown until the controlled
comparison is run. Route choice offers a broader mechanism for redistributing
traffic between parallel itineraries while preserving OD trips and daily mode
decisions. Neither change can guarantee 85% or repair genuinely absent demand.

## A compatible mathematical formulation

For link `l`, let `b_l` be fixed background, `p_t` the tour-consistent marginal
car probability for trip `t`, `q_tr` its conditional route probability and
`A_ltr` the route's link-passage incidence including expansion factors. Then:

`E[flow_l] = b_l + sum_t p_t * sum_r q_tr * A_ltr`.

Personal car ASCs affect the feasible daily tour choices and therefore the
`p_t`; they are not independently adjustable probabilities for each trip.
Route probabilities `q_tr` supply a second, distinct degree of freedom. If
background route choice also changes, its contribution must be recomputed rather
than treated as an immutable `b_l`.

Packed sparse path incidence and native parallel flow reductions would reuse
the existing architecture. The route set can be cached and extended only when
network costs change materially. A conditional route-choice logsum can keep car
utility consistent with the available itineraries. Counts alone cannot uniquely
identify all personal ASCs and route preferences; priors, constrained parameter
families and independent validation remain necessary. There is no justified
global-optimum guarantee for the full congestion, route and mode-choice problem.

## What the literature contributes

- [Flötteröd, Bierlaire and Nagel (2011), Bayesian Demand Calibration for Dynamic
  Traffic Simulations](https://pubsonline.informs.org/doi/abs/10.1287/trsc.1100.0367)
  develops disaggregate Bayesian calibration using traffic measurements and a
  behavioral simulation prior. It supports calibrating individual travel
  decisions while preserving prior behavioral information.
- [Duncan et al. (2020), Path Size Logit route choice models](https://orbit.dtu.dk/en/publications/path-size-logit-route-choice-models-issues-with-current-models-a-/)
  addresses correlation from overlapping paths and the distortion introduced
  by implausible route alternatives. This motivates a carefully constructed
  route set and overlap correction rather than independent logit probabilities
  over nearly duplicate paths.
- [Guarda and Qian, Statistical inference of travelers' route choice preferences
  with system-level data](https://arxiv.org/abs/2204.10964)
  formulates route-utility estimation from aggregate observations as a bilevel
  problem. This provides a methodological precedent for fitting route behavior
  from counts and speeds, beyond modifying mode constants alone.
- [UK Department for Transport, TAG Unit M3.1](https://www.gov.uk/government/publications/tag-unit-m3-1-highway-assignment-modelling)
  treats network coding, route choice, demand and assignment convergence as
  separate validation tasks. Its network checklist includes turn restrictions.
  Its GEH guidance uses hourly flows for each modeled period; our daily/24 GEH
  remains a useful fit diagnostic but is not equivalent to validating hourly
  traffic profiles against that standard.

## Reproducing the report

The normal analysis entry point is `analysis.mode_choice.run`. Set
`analysis.mode_choice.result_path` to the completed `mode_choice.run` result
directory. The saved manifest pins the population, tour batches, survey inputs
and count snapshot used in that run. Set `analysis.mode_choice.output_path` to a
new destination and run Synpp with that analysis stage only.

The generated report includes production-style Swiss-resident mode-share
comparisons, personal car-ASC distributions and all-vehicle count comparisons.
French residents are excluded from population panels and ASC distributions,
while their vehicle passages remain in traffic-count comparisons. This review's
supplementary `diagnostics/count_feasibility.csv` identifies the four link groups
above and is conditional on the final saved route state.
