# Joint destination model

`secondary_nn_joint_training: true` (the NN default) trains the regional,
subregional, fine-cell and origin-centred short-range choice heads together.
RDA source code and its configuration are unchanged. Existing population and
primary-location contracts remain `(locations, convergence)` with activity indices.
Set the option to `false` to retain the separately fitted historical models.
A joint checkpoint requires fresh training; historical checkpoints remain
readable through their recorded configuration in the comparison report.

## Inputs and architecture

`joint_inputs` prepares one aligned person/trip matrix. Four `prepare_*` stages
write ragged alternatives, physical geometry and policy offsets to NumPy files.
Spatial joins, opening-hour checks, detour lookups and feature preparation happen
once, rather than in every epoch. Each minibatch pads only its own alternatives;
there is no national padded candidate matrix.

All four heads share a 32-dimensional person encoder, a 16-dimensional dynamic
trip/chain encoder, a 32-dimensional fused context and a nine-coefficient radial
basis head. Each choice head retains its own attractiveness network. OSM features
pass through the existing 8- then 4-dimensional compression. Car availability,
PT subscription one-hot indicators, licence, bike availability, home and origin
OVGK, purpose-specific destination OVGK and the remaining activity-chain features
remain available. `secondary_nn_use_target_distance: false` removes the target
from the input matrix and prediction policy; observed distances still supervise
training losses. The remaining daily budget is still an input in both variants.

The coordinate-based hierarchy uses H3 resolutions **5, 7, 11**, with every finer
polygon intersected with its ancestors. A node is identified by its full coordinate
path. Survey labels are matched to the nearest eligible open catalogue facility
within `secondary_nn_match_max_m` (250 m), rather than labeling an empty fine cell.
Original survey coordinates remain the error reference. The checkpoint's
`training_history.json` records the matching retention and weights by purpose.
This matching can exclude activities poorly covered by the catalogue; inspect
that audit when interpreting results.

## Training and validation

One optimizer updates all heads and shared parameters. Person weights enter each
head's loss. Conditional negative log likelihood learns destination attractiveness.
The fine and short heads additionally receive log-distance CRPS (weight 0.1) and
CDF Brier scoring at 0.5/1.5/5 km (weight 0.1). With a target input, an individual
relative-radius Huber penalty (weight 0.5) penalizes underestimation twice as much
as overestimation, with a small distance-dependent tolerance.

With a target input, the regional and subregional heads also receive an explicit
distance penalty. For a candidate's clipped-cell bounding box, preparation computes
the minimum and maximum possible distance from the trip origin, expanded by the
catalogue matching tolerance. This conservative interval avoids penalizing a large
region merely because its representative point does not match the target radius.
If the target is outside the interval, the expected relative Huber penalty is
added to the head's negative log likelihood. Cells wholly too close receive the same
penalty as equally distant overshooting cells. The default weight is
`secondary_nn_joint_hierarchy_distance_loss_weight: 0.5`; zero disables it.
Neither this penalty nor its prepared arrays are used without a distance input.
The intervals are conservative geographic bounds, not guarantees that an eligible
facility exists at every radius within a cell. The fine/short losses and prediction
policy retain their existing definitions. Retraining requires rebuilding
`prepare_regional` and `prepare_subregional`; old reports and checkpoints stay
unchanged. Training history records the enabled option and its weight.

An additional BCE score calibrates **unconditional hierarchy** mass within those
three radii. It multiplies all three conditional probabilities, retaining complete
sibling normalizers, so nearby probability can be corrected at the regional head.
It is evaluated on one randomly selected row every eight training minibatches;
its weight is `secondary_nn_near_mass_weight` (0.5). It uses representative fine-cell
points, an approximation to facility positions. No learned routing classifier or
repeated cross-fitted expert fits are required.

A common 10% person test partition is excluded before fitting any scalers or models.
A separate 10% person stopping partition is withheld throughout. During the first
30 epochs, five development folds rotate validation every three epochs without
reinitializing the model. Afterwards all development people train while the fixed
stopping people determine learning-rate reduction and early stopping (patience 8).
The best checkpoint after warmup is restored. Defaults are 120 maximum epochs,
64 observations per minibatch and a 16,384-candidate padding budget. Torch training
uses four threads by default; population assignment uses the configured workers.

## Consistent eligibility and prediction

Training labels and alternatives, hierarchy calibration, population inference and
report replay use the same purpose pools and opening schedules. Opening checks
call the existing RDA schedule functions without modifying them: the whole stay
must fit within the configured tolerance; unknown hours do not exclude a place.
Unique schedules and sparse node membership keep inference checks small. The
existing graded PT factor is also applied during training, with the same driver
and subscription strength as inference.

A conservative soft chain factor penalizes candidates whose shortest possible
route through the candidate and the next known home/work anchor exceeds the
remaining daily distance budget. Cell extents and 250 m matching uncertainty
protect coarse cells. It approaches a positive floor of 0.05, preserving all
eligible alternatives. Missing anchors leave this factor neutral. This is a soft
budget rule, not a routed chain feasibility guarantee.

With a supplied target, trips up to 1.5 km use neural short-range attractiveness
and a distance-compatibility kernel on actual facilities. Longer trips use the
hierarchy. The short expert always queries the same bounded origin neighbourhood
in training and inference (1.8 km plus cell-extent allowance).

Without a target, draw a facility from the hierarchy distribution H. Its actual
displacement determines a refinement probability a(r), equal to one through
1.2 km and decreasing smoothly to zero at 1.8 km. Refined draws come from the
origin-centred local distribution Q, tapered by the same a and normalized to Q_a.
The resulting distribution is `(1-a)H + E_H[a] Q_a`. It sums to one and preserves
all hierarchy mass beyond 1.8 km. There is no hierarchy-proposed radius supplied
to the local expert. If no eligible local facility exists, keep the hierarchy draw.
Short training labels cover the overlap through 1.8 km with the same taper.

`wrapper.apply_hard_masks(...)` accepts masks aligned with the coarse, medium,
detailed and short choice sets. Restrictions are intersected with purpose support,
synchronized across experts and propagated through opening-hour support. They
cannot re-enable an ineligible destination. All-zero national support raises an
error. Rebuild the wrapper to reset restrictions.

## Focused cluster runs

From the repository root:

```bash
uv run python scripts/submit_secondary_joint.py --dry-run
uv run python scripts/submit_secondary_joint.py
```

The source configuration defaults to `config_dib_10.yml`; use `--base-config` to
select another completed RDA population. The launcher creates two private configs,
one read-only input snapshot and separate NN working directories. It copies the
consumed population artifacts before another source run can overwrite them.
Configuration, source identities and job IDs are recorded under
`logs/secondary_joint_<UTC timestamp>/`. Generated artifacts remain ignored.

The focused runner freezes cached upstream stages only in its own process. This
cuts invalidation paths from NN-enriched destinations back to primary locations;
it changes neither upstream stage source nor installed Synpp. The checked graph
contains OSM enrichment, NN destination preparation, shared input/candidate stages,
joint training and secondary prediction. It never rebuilds the population or
MATSim. Normal full-pipeline execution still uses ordinary Synpp dependencies.

Jobs use `scripts/run_secondary_locations.sh`, the base configuration's CPU count
and **5G per CPU**. The existing modules/proxy setup is preserved. A comparison
report job depends on successful completion of both NN jobs; `--no-report` omits
it. The restored RDA reference manifest records its snapshot origin explicitly.
Use the generated three configs with `analysis/secondary locations/generate_report`
to repeat the comparison. The report records the joint checkpoint and its training
history, and reports a person-held-out subset separately from fitted-data replay.

These changes improve model consistency and resolution; improvement in real
behavior and generalization must be checked in the completed held-out comparison.

## Independent learning rates for private heads

The shared encoders, fusion and radial head occupy one AdamW parameter group.
Each of the four private heads has its own group; shared parameters are included
exactly once. All groups inherit `secondary_nn_joint_learning_rate` (0.001)
unless individually overridden:

```yaml
secondary_nn_joint_shared_learning_rate: 0.001
secondary_nn_joint_regional_learning_rate: 0.001
secondary_nn_joint_subregional_learning_rate: 0.001
secondary_nn_joint_local_learning_rate: 0.001
secondary_nn_joint_short_learning_rate: 0.001
```

`secondary_nn_joint_head_lr_control: true` enables an adaptive controller inspired
by [MAGPIE's head-specific stopping and resurrection](https://aclanthology.org/2024.lrec-main.952.pdf).
Our controller changes learning rates instead of freezing private heads. Shared
layers keep learning, and every head continues to contribute its full loss gradient
to them. The inference architecture and destination policies do not change.

Automatic decisions start only after the rotating-fold warmup, on fixed stopping
people. A separate fixed subset of development rows is evaluated with dropout
disabled and without optimizer updates. This subset never includes stopping or
test people. Its maximum size is
`secondary_nn_joint_head_lr_monitor_rows` (4096). Per-head training/validation
metrics are globally survey-weighted; short-range taper weights retain their
training definition. The periodic hierarchy-calibration term stays separate
from per-head metrics.

The controller uses three-epoch averages and a relative change threshold of 0.5%
(with an absolute floor of 0.0001). If a head has not improved for eight monitored
observations, validation worsens and training improves, its private learning rate
is multiplied by 0.1. A minimum five-epoch hold follows. Stable losses keep that
rate; further reductions require additional overfitting relative to the latest
transition. If both losses instead worsen beyond their transition baseline,
the controller tries recovery by multiplying the rate by two, capped at the
current normal scheduled rate. This is a heuristic for adaptation to a changing
shared representation, not proof of representation drift.

The controls are:

| Option suffix after `secondary_nn_joint_head_lr_` | Default |
| --- | ---: |
| `patience` | 8 |
| `hold_epochs` | 5 |
| `window` | 3 |
| `reduction` | 0.1 |
| `recovery` | 2.0 |
| `minimum_scale` | 0.01 |
| `relative_delta` | 0.005 |

The global plateau scheduler adjusts each group's normal rate; temporary private
multipliers are applied afterwards. Recovery therefore cannot undo a global rate
reduction. Early stopping allows the initial monitoring window plus patience,
resets its counter after rate transitions, and waits through the hold period.
The configured maximum epoch count remains a hard limit. Final selection restores
one complete best checkpoint using the combined validation objective; it does not
combine heads and encoders from incompatible epochs. This controller does not
promise that every head reaches its individual optimum.

Each epoch logs private/shared rates, per-head losses, controller states and rate
changes. `training_progress.json` is replaced atomically after each epoch for live
inspection; `training_history.json` contains the completed history and monitor
row indices. Disable the controller to skip the extra development evaluation;
individually configured learning rates remain available.

## Soft target-distance compatibility during hierarchy choices

`secondary_nn_joint_distance_prior: true` adds a symmetric geometry-based offset
to regional, subregional and fine-cell utilities when distance is supplied. The
same offset is used in training, hierarchy calibration and prediction. Distance
outside a cell's conservative radial range incurs a Gaussian penalty, with scale
`max(100 m, secondary_nn_joint_distance_prior_sigma_fraction * target)`; the
fraction defaults to 0.1. Multipliers have a positive floor
`secondary_nn_joint_distance_prior_floor` (0.001), so eligibility is not hard-masked.
The ranges include catalogue matching uncertainty. This lets distance influence
choices before committing to a fine cell. Existing short-range facility scoring
is retained. No-distance models do not use this prior.

Settings and cell bounds are saved with the joint checkpoint. Historical
checkpoints without this field keep their original inference behavior. The prior
is computed from cached cell bounds, without new spatial joins or routing.

For the 48-CPU controller experiment, training is explicitly configured with
`secondary_nn_joint_torch_threads: 48`. Its larger minibatches (256 observations,
65,536 padded-candidate budget) amortize small-network thread overhead. Inference
uses 24 workers with two PyTorch threads each; its per-worker count is configurable
as `secondary_nn_assignment_torch_threads`. Logs and training history record the
actual PyTorch training thread setting. A larger thread count permits parallel
work; it does not guarantee full CPU utilization for every small operation.

## CUDA and resumable training

The project keeps CPU PyTorch as its default `uv` dependency group. CUDA is an
optional extra, installed in a separate project environment so existing CPU jobs
are unaffected:

```bash
UV_PROJECT_ENVIRONMENT=.venv-cuda uv sync --no-default-groups --extra cuda
```

`secondary_nn_joint_device: auto` selects an available, working CUDA device,
otherwise CPU. Explicit `cpu` and `cuda` are supported; explicit CUDA fails clearly
if unavailable. Reusable person and candidate tensors stay on the selected device.
Fixed distance-prior offsets are prepared once in the consuming stage, rather
than reconstructed every epoch. Batch metrics are accumulated on the device
before transferring summaries. Training history records device and phase timings.
Inference checkpoints are exported on CPU and can be loaded by CPU-only jobs.

`secondary_nn_inference_device: auto` also supports device selection. GPU
inference has one model owner rather than one CUDA model per CPU worker. The
existing sequential sampler is still used; compare its throughput against the
parallel CPU assignment before selecting a backend. `cpu` remains an explicit
option when CPU workers provide better total throughput.

Training saves an atomic checkpoint **every 10 complete epochs**, and at early
stopping or the final epoch, including
current and best weights, optimizer, scheduler, per-head controller and random
states. The default directory is `secondary_nn_checkpoints/` directly inside the
existing pipeline working directory, outside disposable stage directories.
Synpp can therefore invalidate a stage without deleting its resumable state.
`secondary_nn_joint_checkpoint_every` controls the interval (default 10); an
abrupt interruption can lose up to that many epochs. Lightweight JSON progress
diagnostics still update every epoch.
`secondary_nn_joint_checkpoint_directory` overrides this directory.

`secondary_nn_joint_resume: true` resumes a compatible checkpoint automatically.
Identity checks cover model/helper code, input features and prepared-array
identities, and training settings. Changing the objective or inputs starts a new
checkpoint file; changing device, thread count or maximum epoch count is allowed.
Cross-device execution is portable but not guaranteed bitwise identical. Set
resume to false to restart deliberately. Earlier runs that did not save weights
cannot be recovered from loss logs alone.

To benchmark the cached inputs without rebuilding the population:

```bash
sbatch --output=logs/secondary_gpu_benchmark_%j.log \
  scripts/run_secondary_gpu_benchmark.sh "$PWD" /path/to/existing/config.yml
```

The benchmark warms the same observations before comparing CPU/GPU training,
with and without hierarchy calibration, and sequential inference on identical
model weights. Results are written under `secondary_nn_benchmarks/` in the
**same working directory**, not in a new pipeline cache. GPU resources and host
memory are explicit in the launcher; memory is requested per CPU.

`scripts/run_secondary_cuda.sh` launches the focused cached-input runner using
the CUDA environment. It requests one GPU, 8 CPUs, 8G per CPU and four hours by
default, and has no CPU-only node constraint. Choose training/inference stages
through the supplied config. Existing CPU launchers keep the default environment.

`secondary_nn_joint_preload_arrays: true` loads prepared training arrays into RAM
once. The current Swiss sample needs about 1.3 GB for these arrays, avoiding
repeated random reads from network-backed memory maps. Set it to false to retain
memory mapping on memory-constrained machines.

A warmed 24-batch benchmark on the cached Swiss sample measured 4.29 seconds on
eight CPU threads versus 1.07 seconds on an RTX 2080 Ti, including hierarchy
calibration. Sequential inference on 64 trips took 0.39 seconds on CPU and 0.44
seconds on GPU. These are bounded throughput measurements, not full-run timing
estimates. The workflow below therefore trains on GPU, then assigns with parallel
CPU workers; the report waits for successful assignment:

```bash
uv run python scripts/submit_secondary_gpu.py /path/to/existing/nn_config.yml \
  --rda-config /path/to/rda_config.yml \
  --no-distance-config /path/to/nn_no_distance_config.yml
```

This writes focused configuration manifests under `logs/` and reuses the supplied
NN working directory and prepared prerequisites. It verifies those prerequisites
before submitting jobs. Add `--dry-run` to check the manifests without submission.
