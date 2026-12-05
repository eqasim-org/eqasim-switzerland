# Shared elevation cache

`ElevationEstimator` shares `data_path/osm/elevations.csv` between network
construction and survey preparation. Concurrent jobs coordinate through a
persistent `elevations.csv.lock` file using Linux advisory file locks. Do not
remove that lock file while jobs are using the cache.

Readers take a shared lock. Writers take an exclusive lock, reread the latest
cache and merge only their newly fetched coordinates. This preserves additions
from other jobs and prevents stale snapshots from replacing newer values.
API requests happen outside the lock, so unrelated jobs can fetch concurrently.
Jobs that find all elevations in the cache do not rewrite it.

Updates are written and flushed to a temporary file in the same directory,
then atomically replace the CSV. Readers see a complete old or new file.
A failed write leaves the previous CSV intact; an empty legacy CSV is treated
as a cache miss. Malformed column schemas raise an error.

All writers must use the updated implementation and a shared filesystem that
supports file locks. Already running Python processes retain their loaded code;
restart those jobs before relying on this protection. A process killed during
a temporary-file write may leave a `.elevations-*.csv` file, without replacing
the published cache.
