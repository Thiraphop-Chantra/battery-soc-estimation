"""Coulomb-counting reference (decision D28): what the lab protocol alone gives, no learning.

SOC = 1 - Q / C_(k-1): the charge counted since the start of the discharge over the capacity
the previous discharge measured. It is S1's ``soc_prev`` column; cycle 1 has no previous
capacity and uses the rated 2.0 Ah, with the charge counted since load-on. It needs two things
only this protocol guarantees: every discharge starts from full, and the previous discharge
ran to the cutoff. It is scored next to the models and never used to choose anything.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from soc_estimation.data.label import RATED_CAPACITY_AH
from soc_estimation.models.features import charge_since_load


def cc_prev(rows: pd.DataFrame) -> np.ndarray:
    """Coulomb-counted SOC in % for every row."""
    prev = rows["soc_prev"].to_numpy(dtype=float)
    out = 100.0 * prev
    first = np.isnan(prev)
    if first.any():
        q = charge_since_load(rows)
        out[first] = 100.0 * (1.0 - q[first] / RATED_CAPACITY_AH)
    return out
