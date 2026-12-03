# Preserve regional input mode shares

`matsim.cutter.scenario` enables `eqasim:alphaCalibration` for regional simulations
with a `keep_canton:` list selected by
`matsim.cutter.cantons.regional_calibration_cantons(context)`. The exported regional
config uses the same function. It includes each canton for which **strictly more
than 40% of its full area** falls inside `extent_path`. Areas are measured in
EPSG:2056; multiple features of the same canton are dissolved before measuring.
The list is sorted by name. An empty selection raises a descriptive error.

Canton polygons and normalized names come from `data.spatial.cantons`, including
its optional external-population canton `fr` when `include_external_population`
is true. The French canton follows the same area rule; it is not always appended.
Its denominator is the configured external-region geometry, not all of France.
For `config_dib_10.yml`, that geometry is the cut extent itself: `fr` has 100%
coverage, Geneva about 87.01%, and Vaud about 9.57%. The selected list is therefore
`keep_canton:fr;geneva`.

All five passenger modes are calibrated with `beta=0.2`. The intermediate
`matsim.cutter.runCutter` config disables calibration while constructing the cut;
`matsim.cutter.run_scenario` launches the assembled config with calibration enabled.
This regional setting applies independently of the national alpha-calibration
switch. No survey target CSV is used (`filePath` is empty).

The Java `KeepCantonAlphaCalibrator` snapshots trip-weighted shares from the input
population's selected plans at initialization, grouped by person `cantonName`.
Thus it preserves shares inherited from the national simulation **for the
population and trips retained in the cut**, rather than importing full national
canton totals.

Starting after the first iteration, feedback adjusts the selected cantons' mode
constants toward these fixed targets. PT stays the reference; global constants
and other cantons stay unchanged. This is a calibration target, not a hard
constraint. Freight, cross-border persons, trips touching outside activities,
zero-distance trips and trips without endpoint coordinates are excluded.

Every selected canton must have eligible input trips; area coverage alone does
not guarantee this. Java fails explicitly if a selected canton has none. Inspect
`keep_canton_initial_shares.csv` for the target snapshot and
`ITERS/it.N/N.keep_canton_shares.csv` for convergence. A new run captures a fresh
snapshot from its own input plans.
