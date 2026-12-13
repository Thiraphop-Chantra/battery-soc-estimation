"""Synthetic NASA-format cycles for tests: realistic shapes with values known by construction.

A discharge has `n_pre` rest samples (I = 0), `n_load` samples at a constant `current`, then
`n_post` rest samples while the voltage relaxes. Under load the voltage falls linearly from
3.95 V to 2.80 V, the cutoff sample reads 2.65 V and `overshoot` further samples fall by 0.15 V
each, so the first loaded sample below 2.7 V sits at index n_pre + n_load - overshoot - 1.
With I = 0 at rest and a constant current, the trapezoidal charge up to that sample is
dt * |I| * (n_load - overshoot - 1 + 0.5) / 3600 Ah (half a step for the load switching on).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io as sio

from soc_estimation.data.nasa_mat import RawCycle, parse_cycle

DISCHARGE_START = (2008.0, 4.0, 2.0, 15.0, 25.0, 41.593)


def cutoff_index(n_pre: int = 2, n_load: int = 300, overshoot: int = 2) -> int:
    return n_pre + n_load - overshoot - 1


def discharge(
    n_pre: int = 2,
    n_load: int = 300,
    n_post: int = 10,
    dt: float = 9.4,
    current: float = -2.0,
    v_rest: float = 4.19,
    overshoot: int = 2,
    capacity: float | None = 1.5,
) -> dict:
    """Arrays of one discharge record under the field names the .mat files use."""
    n_main = n_load - overshoot - 1
    v_load = np.concatenate(
        [np.linspace(3.95, 2.80, n_main), [2.65], 2.65 - 0.15 * np.arange(1, overshoot + 1)]
    )
    v_end = v_load[-1]
    v_post = v_end + (3.3 - v_end) * (1 - np.exp(-np.arange(1, n_post + 1) / 3.0))
    voltage = np.concatenate([np.full(n_pre, v_rest), v_load, v_post])
    cur = np.concatenate([np.zeros(n_pre), np.full(n_load, current), np.zeros(n_post)])
    temp = np.concatenate(
        [np.full(n_pre, 24.0), np.linspace(24.0, 36.0, n_load), np.linspace(35.5, 31.0, n_post)]
    )
    n = n_pre + n_load + n_post
    data = {
        "Voltage_measured": voltage,
        "Current_measured": cur,
        "Temperature_measured": temp,
        "Current_load": cur.copy(),
        "Voltage_load": np.where(cur != 0, voltage - 0.95, 0.0),
        "Time": np.arange(n) * dt,
    }
    if capacity is not None:
        data["Capacity"] = capacity
    return data


def charge(n: int = 200, dt: float = 2.9, v_start: float = 3.4) -> dict:
    """Arrays of one CC-CV charge record: 1.5 A up to 4.2 V, then a decaying current."""
    k = np.arange(n)
    voltage = np.minimum(v_start + (4.2 - v_start) * k / (0.6 * n), 4.2)
    cur = np.where(k < 0.6 * n, 1.5, 1.5 * np.exp(-(k - 0.6 * n) / (0.08 * n)))
    return {
        "Voltage_measured": voltage,
        "Current_measured": cur,
        "Temperature_measured": np.full(n, 24.5),
        "Current_charge": cur.copy(),
        "Voltage_charge": voltage + 0.3,
        "Time": k * dt,
    }


def cycle(kind: str, data: dict, start: tuple = DISCHARGE_START, ambient: float = 24.0) -> dict:
    return {
        "type": kind,
        "ambient_temperature": ambient,
        "time": np.asarray(start, dtype=float),
        "data": data,
    }


def raw(data: dict, kind: str = "discharge", ordinal: int = 1, battery: str = "B9999") -> RawCycle:
    """A RawCycle from file-style arrays, as the reader would build it."""
    return parse_cycle(battery, ordinal - 1, ordinal, cycle(kind, data))


def write_mat(path: Path, battery: str, cycles: list[dict], extra: dict | None = None) -> Path:
    """Save cycles in the NASA layout: variable `battery` holding a struct with field `cycle`."""
    arr = np.empty((1, len(cycles)), dtype=object)
    for i, c in enumerate(cycles):
        arr[0, i] = c
    sio.savemat(path, {battery: {"cycle": arr}, **(extra or {})})
    return path
