# eqasim Java runtime

`matsim.runtime.eqasim` builds the Switzerland JAR from
`https://github.com/eqasim-org/eqasim-java.git` by default:

```yaml
eqasim_branch: cmdp_new_developments
eqasim_commit: 5cfcd659930d11fbd72ea67f2acccd06546e9f3d
```

The pinned SpeedyALT router checks whether the final turn into the destination
link is legal. It keeps separate landmark distances for each approach and
applies the inclusive cost limit to the links between the two endpoints.
The [transit mapper](../scenario/network/gtfs_request_stops.md) uses the same
routing rules when matching scheduled services.

The default pins the Java runtime and its bundled Linux/Windows Rust router,
including rate-limited routing health and memory diagnostics. No Rust installation
is required when using these bundled libraries.

An explicit `-1` (an integer or string) selects the latest commit on the configured branch.
Normal Synpp validation queries the remote branch commit and rebuilds the
runtime when it changes. This requires access to the Git repository, including
when checking a cached runtime. Debug mode can bypass cache validation.

Set `eqasim_commit` to another commit hash or tag to select a different revision. The
configured branch must exist; cloning retains its full history so older commits
on that branch remain available for checkout.

Providing `eqasim_path` uses that existing JAR instead of cloning or building.
Its modification time controls cache validation; no remote Git check is made.

Java sources are built as provided by the selected branch or commit, without
pipeline patches. The current `cmdp_new_developments` branch contains the
late-departure guard and bundles the memory-corrected Rust router libraries.
