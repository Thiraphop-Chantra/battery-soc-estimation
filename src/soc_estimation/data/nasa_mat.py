"""Read a NASA PCoE battery file (.mat) into one record per cycle with canonical field names.

The file holds a single variable named after the battery (for example ``B0005``) whose field
``cycle`` is a struct array of charge, discharge and impedance operations. Field names differ
between README.txt and the files (the discharge load channels are ``Current_load`` and
``Voltage_load`` in the files but ``Current_charge`` and ``Voltage_charge`` in the README), so
both spellings map to the same canonical key. A missing required field is reported in
``RawCycle.missing`` instead of raising: the quality rules decide what happens to the cycle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from scipy.io import loadmat

# Canonical key -> field names accepted in the file, first match wins.
FIELDS: dict[str, tuple[str, ...]] = {
    "time": ("Time",),
    "voltage": ("Voltage_measured",),
    "current": ("Current_measured",),
    "temperature": ("Temperature_measured",),
    "current_load": ("Current_load", "Current_charge"),
    "voltage_load": ("Voltage_load", "Voltage_charge"),
}
REQUIRED = ("time", "voltage", "current", "temperature")
TIME_SERIES_KINDS = ("charge", "discharge")


@dataclass(frozen=True)
class RawCycle:
    """One operation as recorded. ``ordinal`` counts cycles of the same kind from 1.

    ``current_load``/``voltage_load`` hold the load-side channels of a discharge and the
    charger-side channels of a charge. Impedance cycles carry no arrays (they are not used).
    """

    battery: str
    mat_index: int
    kind: str
    ordinal: int
    start: datetime
    ambient_c: float
    arrays: dict[str, np.ndarray] = field(repr=False)
    capacity_field: float | None = None
    missing: tuple[str, ...] = ()


def matlab_datevec(vec) -> datetime:
    """MATLAB date vector [Y, M, D, h, m, s.fff] -> datetime (microsecond resolution)."""
    y, mo, d, h, mi, s = (float(v) for v in np.asarray(vec, dtype=float).ravel())
    return datetime(int(y), int(mo), int(d), int(h), int(mi)) + timedelta(seconds=s)


def _battery_variable(mat: dict) -> str:
    names = [k for k in mat if not k.startswith("__")]
    if len(names) != 1:
        raise ValueError(f"expected one battery variable in the file, found {names}")
    return names[0]


def parse_cycle(battery: str, index: int, ordinal: int, raw: dict) -> RawCycle:
    """One cycle as ``loadmat(..., simplify_cells=True)`` returns it -> RawCycle."""
    kind = str(raw["type"])
    data = raw.get("data") or {}
    arrays: dict[str, np.ndarray] = {}
    missing: list[str] = []
    if kind in TIME_SERIES_KINDS:
        for key, names in FIELDS.items():
            name = next((n for n in names if n in data), None)
            if name is None:
                if key in REQUIRED:
                    missing.append(key)
                continue
            arrays[key] = np.atleast_1d(np.asarray(data[name], dtype=float)).ravel()
    capacity = data.get("Capacity") if kind == "discharge" else None
    return RawCycle(
        battery=battery,
        mat_index=index,
        kind=kind,
        ordinal=ordinal,
        start=matlab_datevec(raw["time"]),
        ambient_c=float(raw["ambient_temperature"]),
        arrays=arrays,
        capacity_field=None if capacity is None else float(capacity),
        missing=tuple(missing),
    )


def read_mat(path: Path) -> list[RawCycle]:
    """All cycles of one battery file, in file order."""
    mat = loadmat(path, simplify_cells=True)
    battery = _battery_variable(mat)
    raw_cycles = mat[battery]["cycle"]
    if isinstance(raw_cycles, dict):  # a file with a single cycle
        raw_cycles = [raw_cycles]
    counts: dict[str, int] = {}
    out = []
    for index, raw in enumerate(raw_cycles):
        kind = str(raw["type"])
        counts[kind] = counts.get(kind, 0) + 1
        out.append(parse_cycle(battery, index, counts[kind], raw))
    return out
