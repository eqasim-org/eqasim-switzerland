# Profiling repeated mode choice

The November 2026 SUMO run processed 6,858,454 mode-choice trips in approximately
52 seconds per population evaluation. Network calibration added about two seconds
of parameter updates: median recorded `evaluation_seconds` was 53.66 and median
`update_seconds` was 1.97. Most work was therefore in the shared selection path.

## Canton experiment

`tests/benchmarks/profile_mode_choice_canton.py` profiles a completed run without
rerouting, changing parameters, modifying its cache, or running a simulator.
It resolves the exact recorded tour batches and compares streaming NumPy,
streaming JAX and retained-input JAX. Local benchmark scripts and artifacts are
intentionally ignored by Git, following the repository test policy.

Geneva has 408,614 trips, 160,393 tours and 11 person batches in this run.
Wall measurements on the profiling machine (six allocated CPUs) gave:

| Streaming JAX component | Approximate seconds |
| --- | ---: |
| Recreating per-tour seeded random tapes | 5.75 |
| Other runtime preparation | 1.46 |
| Sampling, including random-tape assembly | 1.96 |
| Parquet reads | 0.14 |
| Results and other work | 0.22 |
| Total | 9.53 |

Array conversion was about 0.02 seconds, already included in preparation. It is
not the main bottleneck. The profile counted 160,393 calls to `generate` per
streaming evaluation: one new SeedSequence/generator per tour. Streaming closes
PreparedBatch objects and releases their draws, so the next evaluation repeats
that work despite retaining a topology cache and prepared utility columns.

Keeping prepared batches and random draws reduced the warm JAX canton evaluation
to about 1.57 seconds. The retained numeric arrays were 29 MB; that excludes
Python objects, DataFrame buffers, topology and JAX memory. JAX handled 82% of
trips in this canton. The remaining NumPy groups cost a disproportionate share
of sampling time. Lazy Polars utility calculations would not address the large
random-generator initialization cost: those utilities are already precomputed.

These timings use warmed inputs and exclude cold JAX compilation. They are not
a direct prediction of the full population's wall time on another machine.
cProfile runs are stored separately because instrumentation adds overhead.

## Exact-draw bulk gather

Sampling previously fetched every retained tour tape through `_noise` and then
stacked the slices in Python. It now gathers them using a strided view and native
row indexing, without allocating a tour-by-draw integer-index matrix. Partial
retention and nonzero draw indices preserve the existing fallback.

An interleaved real-canton A/B test measured 2.21 seconds for the old cached path
and 1.60 seconds for the bulk-gather path (medians), with identical choices. This
separate experiment controls for ordering but remains subject to cluster load.
Regression checks cover probability and Gumbel sampling, zero/partial/full
retention, alternate draw indices, passenger history and vehicle continuity.

## Fast configuration and memory

The defaults now use the faster cached Gumbel path:

```yaml
mode_choice_person_batch_size: 15000
mode_choice_sampling_method: gumbel
mode_choice_cache_prepared_batches: true
mode_choice_random_strategy: circular
mode_choice_random_cache_max_values: 4000000
```

The current circular strategy shares a four-million-value seeded pool across
batches (about 32 MB plus wraparound padding). Stable person/tour offsets make
rebatching and canton selection reproducible. Repeated pool positions introduce
cross-agent dependence by design. The earlier independent-stream benchmarks
below used 32 million retained values; their measurements remain historical.
Independent streams can still be selected explicitly and need a sufficient
retention budget to avoid regenerating draws. Prepared inputs and JAX consume
additional memory beyond the random pool.

Low-memory partners can disable prepared-batch caching to stream inputs instead.
A further low-memory
improvement would retain compact numeric grouping/noise independently of full
prepared batches, or load prepared numeric blocks through memory mapping.
Keeping small LRU caches alone does not guarantee hits when every evaluation
scans a working set larger than the cache in the same order.

The whole-population benchmark (Slurm job 23151629) used 24 CPUs on EPYC 9654,
retained prepared batches and raised the random ceiling. For all 6,858,454 trips
in 189 batches, warm evaluations took 10.13, 10.21 and 10.14 seconds (median
10.14), with identical choices. The cold evaluation took 60.37 seconds. The
process peaked at 2,782.7 MiB RSS, including benchmark result references and JAX
runtime; this is an observed benchmark footprint, not a production memory limit.
Prepared numeric arrays accounted for 487.3 MB and included 9,573,992 retained
random values covering all 2,715,538 tours.

Warm sampling took 8.71 seconds: about 5.47 seconds in NumPy fallback groups and
1.84 seconds in JAX dispatch/sampling. Result assembly and remaining work took
about 1.45 seconds. NumPy handled 1,176,527 trips (17.2% of trips), making those
groups the next measured optimization target. No Parquet reads or random-tape
construction occurred during the warm evaluations.

The local runner is `tests/benchmarks/profile_mode_choice_population.sh`; outputs
go under `tests/_artifacts/population_profile`. It measures selection, not a full
network-calibration iteration with changing agent offsets: add network
accumulation and update costs when assessing the end-to-end target. Using the
previous run's roughly two-second update suggests around 12 seconds per warm
network iteration, but that combined timing has not been measured here. Cold
preparation and compilation remain extra.

## Probability versus Gumbel sampling

A read-only Geneva comparison used the same 408,614 prepared trips, seed, JAX
backend and complete in-memory retention for both methods. After preparing both
models, five alternating-order evaluations per method gave median times of
1.603 seconds for probability sampling and 1.524 seconds for Gumbel sampling:
Gumbel was about 4.9% faster on this canton. Each method reproduced its own
choices exactly across repeats; choices need not match between methods.

Probability retained 569,007 float64 draws (4.55 MB), while Gumbel retained
1,722,119 (13.78 MB). Thus the small speed advantage used about three times as
much random-cache memory. Cold timings are not directly comparable because the
second model benefits from shared runtime initialization. This test does not
by itself establish a whole-population speed difference or change the default
method. Local artifacts are `tests/_artifacts/sampling_comparison/geneva.json`;
the benchmark is `tests/benchmarks/compare_mode_choice_sampling.py`.

The subsequent national comparison (completed job 23154527, 24 CPUs on EPYC
9654) covered 6,858,454 trips, 2,715,538 tours and 189 batches. Five alternating
warm runs per method gave:

| Method | Median seconds | Warm range, seconds | Retained random values | Noise memory, MB |
| --- | ---: | ---: | ---: | ---: |
| Probability | 10.147 | 10.000–10.196 | 9,573,992 | 76.59 |
| Gumbel | 9.615 | 9.598–9.975 | 28,977,489 | 231.82 |

Gumbel reduced median evaluation time by 5.24% (0.53 seconds), with about three
times the noise memory. All tours' draws were retained, and each method's
choices were identical across repeats. Cold runs took 53.22 and 51.21 seconds,
respectively; shared runtime initialization prevents a clean cold-start
comparison. These are selection timings without network updates or rerouting.

The Gumbel draw count exceeds the earlier 16-million probability benchmark budget. For this
population, use at least 29 million retained values (for example 32 million)
when choosing Gumbel and retaining all random draws. This is population-specific,
not a general bound. This benchmark initially left production defaults unchanged;
the subsequently selected defaults are listed above.
Results: `tests/_artifacts/sampling_comparison/population.json`.

## Increasing person batches to 15,000

Gumbel is now the default sampling method; probability remains configurable.
A national comparison (completed job 23155911) used Gumbel, retained prepared
inputs and all 28,977,489 random values, and alternated five warm evaluations
per batch size on 24 EPYC 9654 CPUs:

| Persons per batch | Batch files | Median warm seconds | Warm range, seconds |
| --- | ---: | ---: | ---: |
| 10,000 | 189 | 9.666 | 9.601–10.017 |
| 15,000 | 128 | 8.832 | 8.784–8.857 |

The larger batches reduced warm evaluation time by 8.6%. They produced exactly
the same choices for all 6,858,454 trips; every repeat also reproduced its own
choices. Rebatching preserved residence-canton boundaries, complete person days,
static utilities and original tour patterns. It wrote new benchmark files and
did not modify upstream caches or reroute trips.

Cold selection took 51.75 and 49.11 seconds, respectively, but shared runtime
initialization makes that comparison less controlled. Both models were retained
in one process; peak memory therefore does not measure either variant alone.
Network calibration updates are excluded. The tested larger size is now the
default:

```yaml
mode_choice_person_batch_size: 15000
```

For the cached Gumbel path on this population also enable prepared-batch caching
and allow 32 million retained random values, as described above. The benchmark
runner is `tests/benchmarks/compare_mode_choice_batches.py`. Its files and results
are under the configured scratch benchmark directory:
`/cluster/scratch/dabdelkader/cache_sumo/mode_choice_benchmarks/batches_15000`.

## Four-million-value circular noise experiment

Completed job 23157809 compared the current independent Gumbel streams with a
shared circular buffer of four million values, wrapping the offset to zero.
The national test reused the same 128 batches of up to 15,000 persons, 6,858,454
trips and JAX backend on 24 EPYC 9654 CPUs. A short repeated prefix handled
windows crossing the buffer boundary without per-selection modulo matrices.
Seven alternating warm evaluations per variant gave:

| Noise storage | Median seconds | Warm range, seconds | Noise memory, MB |
| --- | ---: | ---: | ---: |
| Independent per-tour draws | 8.591 | 8.440–8.730 | 231.82 |
| Shared four-million-value circle | 8.531 | 8.479–8.614 | 32.00 |

The circular median was 0.060 seconds (0.7%) lower, with overlapping run ranges
and two of seven pairs slower. This did not establish a useful robust speedup;
the experiment initially retained independent streams. The subsequent user
choice adopted the circular pool as the default for its lower memory footprint.
Repeating noise also introduces dependence between tours sharing buffer positions.
Both variants reproduced their own choices across repeats, but choices differed
between variants as expected. For example, selected car trips were 2,269,329 and
2,270,063, respectively; that comparison alone does not assess calibration quality.

The circular implementation is confined to the ignored benchmark and is not
used by production code. It constructs and discards independent tapes before
attaching the pool, so its preparation time is intentionally excluded. The test
measures warm selection speed and noise-array storage, not cold generation time
or separately measured total process memory. The benchmark source is
`tests/benchmarks/compare_mode_choice_circular_noise.py`; results are
`tests/_artifacts/circular_noise/population.json`.

## Fit limits

More evaluations do not by themselves fix demand coverage. The analyzed run has
2,924 of 5,981 positive-weight count targets outside the fixed-route demand
envelope. Such targets are below fixed background or above all eligible
candidate-driver demand. Their coverage, route matching and background demand
need investigation independently of reducing evaluation time.
