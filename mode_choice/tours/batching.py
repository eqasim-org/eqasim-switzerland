"""Person-count batches preserve full days and parking-duration dependencies."""
import numpy as np
from mode_choice.defaults import CALIBRATION_CANTON_COLUMN


def canton_person_batches(trips, batch_size):
    """Yield canton-homogeneous person batches without collecting all partitions."""
    if trips[CALIBRATION_CANTON_COLUMN].null_count():
        raise ValueError("Every person's residence canton is required for tour batches")
    residents = trips.select('person_id', CALIBRATION_CANTON_COLUMN).unique()
    if residents['person_id'].n_unique() != residents.height:
        raise ValueError("A person's trips have inconsistent residence cantons")
    trips = trips.sort(CALIBRATION_CANTON_COLUMN, 'person_id', 'trip_index')
    sizes = trips.group_by(CALIBRATION_CANTON_COLUMN, maintain_order=True).len()
    start = 0
    for canton, size in sizes.iter_rows():
        for batch in person_batches(trips.slice(start, size), batch_size):
            yield canton, batch
        start += size


def person_batches(trips, batch_size):
    """Yield zero-copy slices of sorted trips, never splitting a person's day."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError("mode_choice_person_batch_size must be a positive integer")
    if trips.is_empty():
        return
    persons = trips["person_id"].to_numpy()
    starts = np.r_[0, np.flatnonzero(persons[1:] != persons[:-1]) + 1]
    for index in range(0, len(starts), batch_size):
        start = int(starts[index])
        end = int(starts[index + batch_size]) if index + batch_size < len(starts) else trips.height
        yield trips.slice(start, end - start)

