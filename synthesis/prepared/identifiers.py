"""Person identifiers shared by scenario writers and road routing."""

from numbers import Real

import polars as pl


def commercial_person_id(agent_id, kind):
    """Namespace commercial agents separately from resident person IDs."""
    if kind not in {"freight", "lcv"}:
        raise ValueError(f"Unknown commercial population: {kind}")
    if isinstance(agent_id, Real) and float(agent_id).is_integer():
        agent_id = int(agent_id)
    return f"{kind}_{agent_id}"


def commercial_person_ids(column, kind):
    return pl.concat_str(pl.lit(commercial_person_id("", kind)), pl.col(column).cast(pl.String).str.replace(r"^([+-]?\d+)\.0+$", "${1}"))
