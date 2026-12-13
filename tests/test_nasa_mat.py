"""Reader for NASA .mat files: cycle kinds and numbering, canonical fields, field aliases."""

from collections import Counter
from datetime import datetime

import pytest
import synth

from soc_estimation import paths
from soc_estimation.data.nasa_mat import read_mat

B0005 = paths.DATA_RAW / "B0005.mat"
needs_raw = pytest.mark.skipif(not B0005.exists(), reason="data/raw/B0005.mat not present")


@needs_raw
def test_real_file_cycles_and_numbering():
    cycles = read_mat(B0005)
    assert len(cycles) == 616
    assert {c.battery for c in cycles} == {"B0005"}
    assert Counter(c.kind for c in cycles) == {"impedance": 278, "charge": 170, "discharge": 168}
    assert [c.ordinal for c in cycles if c.kind == "discharge"] == list(range(1, 169))
    assert [c.mat_index for c in cycles] == list(range(616))


@needs_raw
def test_real_discharge_has_canonical_fields():
    first = next(c for c in read_mat(B0005) if c.kind == "discharge")
    assert set(first.arrays) == {
        "time",
        "voltage",
        "current",
        "temperature",
        "current_load",
        "voltage_load",
    }
    assert {len(a) for a in first.arrays.values()} == {197}
    assert first.capacity_field == pytest.approx(1.856487420818157)
    assert first.start == datetime(2008, 4, 2, 15, 25, 41, 593000)
    assert first.ambient_c == 24.0
    assert first.missing == ()


def test_readme_field_names_and_missing_capacity(tmp_path):
    data = synth.discharge(capacity=None)
    data["Current_charge"] = data.pop("Current_load")
    data["Voltage_charge"] = data.pop("Voltage_load")
    path = synth.write_mat(tmp_path / "x.mat", "B9999", [synth.cycle("discharge", data)])
    (cycle,) = read_mat(path)
    assert cycle.battery == "B9999"
    assert cycle.arrays["current_load"].tolist() == data["Current_charge"].tolist()
    assert cycle.arrays["voltage_load"].tolist() == data["Voltage_charge"].tolist()
    assert cycle.capacity_field is None


def test_missing_required_field_is_reported_not_raised(tmp_path):
    data = synth.discharge()
    del data["Temperature_measured"]
    path = synth.write_mat(tmp_path / "x.mat", "B9999", [synth.cycle("discharge", data)])
    (cycle,) = read_mat(path)
    assert cycle.missing == ("temperature",)
    assert "temperature" not in cycle.arrays


def test_ordinals_count_each_kind_separately(tmp_path):
    cycles = [
        synth.cycle("charge", synth.charge()),
        synth.cycle("discharge", synth.discharge()),
        synth.cycle("impedance", {"Re": 0.05, "Rct": 0.07}),
        synth.cycle("charge", synth.charge()),
        synth.cycle("discharge", synth.discharge()),
    ]
    read = read_mat(synth.write_mat(tmp_path / "x.mat", "B9999", cycles))
    assert [(c.kind, c.ordinal) for c in read] == [
        ("charge", 1),
        ("discharge", 1),
        ("impedance", 1),
        ("charge", 2),
        ("discharge", 2),
    ]
    assert read[2].arrays == {}


def test_file_with_two_batteries_is_rejected(tmp_path):
    extra = {"B0006": {"cycle": 0}}
    path = synth.write_mat(tmp_path / "x.mat", "B9999", [], extra=extra)
    with pytest.raises(ValueError, match="one battery variable"):
        read_mat(path)
