"""Bounded thread work with deterministic result collection."""

from collections import deque


def ordered_map(executor, function, values, pending_limit):
    """Keep a bounded number of futures; propagate errors in input order."""
    pending = deque()
    for value in values:
        pending.append(executor.submit(function, value))
        if len(pending) >= pending_limit:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()
