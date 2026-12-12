# eqasim Java runtime

`matsim.runtime.eqasim` builds the Switzerland JAR from
`https://github.com/eqasim-org/eqasim-java.git` by default:

```yaml
eqasim_branch: cmdp_new_developments
eqasim_commit: -1
```

`-1` (an integer or string) selects the latest commit on the configured branch.
Normal Synpp validation queries the remote branch commit and rebuilds the
runtime when it changes. This requires access to the Git repository, including
when checking a cached runtime. Debug mode can bypass cache validation.

Set `eqasim_commit` to a commit hash or tag to pin a revision instead. The
configured branch must exist; cloning retains its full history so older commits
on that branch remain available for checkout.

Providing `eqasim_path` uses that existing JAR instead of cloning or building.
Its modification time controls cache validation; no remote Git check is made.

## Rust PT queries beyond the native clock range

The runtime applies `matsim/runtime/patches/rust_pt_late_departure.patch` to its
own Java checkout before compiling. It keeps the selected branch/commit policy,
including `eqasim_commit: -1`. The patch identity participates in cache validation.
Already-patched checkouts are accepted; incompatible source changes fail clearly.
Older Java revisions without the Rust backend are left alone. Supplied JARs are
copied unchanged and must contain any required fixes themselves.

The native timetable uses unsigned 32-bit milliseconds. Finite departures past
that range (about 49.7 days) cannot have a connection in the scenario timetable.
They now return no transit connection through the existing MATSim walk fallback,
instead of throwing from `NativePtRouter.millis`. No time is wrapped, clipped or
converted to another day. Normal in-range searches and strict rejection of
negative/non-finite times are unchanged. The guard was compiled and tested against
the actual failing Java revision with the logged 10-million-second departures.
Current Java includes this guard upstream; the patch also supports older selected
Rust-enabled revisions. The prepared active-mode tables replace the exclusion
sentinels that caused the observed late tour times with finite slow alternatives
(see [prepared trips](../../synthesis/prepared/README.md)). The guard itself does
not retime population plans.
