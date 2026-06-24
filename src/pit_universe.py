"""
Point-in-time (PIT) universe membership - a scaffold for reducing survivorship.

Survivorship bias is this project's #1 documented limitation: applying today's
surviving names to history flatters returns. The honest fix is to restrict the
tradeable universe at each rebalance to the names that were ACTUALLY index
members (or eligible) on that date. This module loads a snapshot-based
membership history and resolves the members as-of any date, leakage-free: it
only ever uses snapshots dated on or before the query date.

Data is the binding constraint. Free sources do not provide a clean,
delisting-inclusive constituent history, so the shipped `nifty_50_history.json`
is partial/approximate (see its own notes). Treat this as the *mechanism*; the
quality of the survivorship correction is only as good as the membership data
fed in. A full correction needs a paid point-in-time constituents dataset.

Membership file format (data/universe/<index>_history.json):
    {"snapshots": [{"as_of_date": "YYYY-MM-DD", "members": ["SYM", ...]}, ...]}
"""

from __future__ import annotations

import json
import os
from typing import Callable, List, Optional, Set

import pandas as pd


def load_membership(path: str) -> Optional[dict]:
    """Load a snapshot membership file, or None if missing/malformed."""
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        return None
    return data if isinstance(data, dict) and data.get("snapshots") else None


def membership_for_index(index_name: str = "nifty_50", data_dir: str = "data") -> Optional[dict]:
    """Convenience loader for data/universe/<index_name>_history.json."""
    return load_membership(os.path.join(data_dir, "universe", f"{index_name}_history.json"))


def snapshot_dates(membership: Optional[dict]) -> List[pd.Timestamp]:
    """Sorted snapshot dates in the membership file."""
    out = []
    for snap in (membership or {}).get("snapshots", []):
        try:
            out.append(pd.Timestamp(snap["as_of_date"]))
        except Exception:
            continue
    return sorted(out)


def members_asof(membership: Optional[dict], asof) -> Set[str]:
    """Members from the most recent snapshot with as_of_date <= asof.

    Leakage-free: never uses a snapshot dated after `asof`. If `asof` precedes
    the earliest snapshot, returns the earliest membership (caller should treat
    very-early dates with caution). Empty set if no usable snapshots.
    """
    if not membership or "snapshots" not in membership:
        return set()
    target = pd.Timestamp(asof)
    snaps = []
    for snap in membership["snapshots"]:
        try:
            snaps.append((pd.Timestamp(snap["as_of_date"]), snap))
        except Exception:
            continue
    if not snaps:
        return set()
    snaps.sort(key=lambda x: x[0])
    eligible = [snap for ts, snap in snaps if ts <= target]
    chosen = eligible[-1] if eligible else snaps[0][1]
    return set(chosen.get("members", []))


def eligibility_fn(membership: Optional[dict]) -> Callable[[object], Set[str]]:
    """Return f(asof) -> set(members), for build_target_weights(eligibility_fn=...)."""
    return lambda asof: members_asof(membership, asof)
