"""Every setting of the S2 run in one place: the full budget and a quick one for tests.

The quick budget runs every job type of every scheme with tiny grids, a couple of epochs and
subsampled final fits, so the test suite can check the whole pipeline (files written, reruns
identical, no dependence on test rows) in about a minute. Its numbers mean nothing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from soc_estimation.models.ann import AnnConfig
from soc_estimation.models.svr import GRID

SEED = 0
SCHEMES = ("main", "temporal", "cross_B0005", "cross_B0007")
SELECTABLE_W = (75.0, 150.0, 300.0, 600.0)
DIAGNOSTIC_W = (900.0, 1200.0)
LATE_S = 600.0  # the window screen scores rows at least this long after load-on

ANN_SPACE: dict[str, object] = {
    "n_layers": (1, 4),
    "width": (16, 32, 64, 128, 256),
    "activation": ("tanh", "relu", "silu"),
    "dropout": (0.0, 0.3),
    "weight_decay": (1e-6, 1e-2),
    "lr": (1e-4, 1e-2),
    "batch_size": (512, 1024, 2048),
    "epochs": (50, 100, 200, 400),
}
SCREEN_ANN = AnnConfig(
    n_layers=3,
    width=64,
    activation="silu",
    dropout=0.0,
    weight_decay=1e-4,
    lr=2e-3,
    batch_size=512,
    epochs=100,
)


@dataclass(frozen=True)
class Budget:
    name: str
    selectable_w: tuple[float, ...] = SELECTABLE_W
    diagnostic_w: tuple[float, ...] = DIAGNOSTIC_W
    screen_ann: AnnConfig = SCREEN_ANN
    screen_seeds: tuple[int, ...] = (0, 1)
    screen_svr_every: int = 4
    svr_grid: dict[str, list[float]] = field(
        default_factory=lambda: {k: list(v) for k, v in GRID.items()}
    )
    svr_every: int = 4  # stage 1 uses every n-th training row of each cycle
    svr_full_every: int = 1  # stage 2, the audit and the final fit use every n-th row
    svr_top: int = 10
    svr_extend: int = 2
    svr_audit_top: int = 20
    svr_audit_random: int = 10
    svr_curve_every: tuple[int, ...] = (16, 8, 4, 2, 1)
    nystroem: tuple[int, ...] = (250, 1000, 4000)
    ann_space: dict[str, object] = field(default_factory=lambda: dict(ANN_SPACE))
    ann_trials: dict[str, int] = field(
        default_factory=lambda: {"main/hist": 60, "main": 30, "other/hist": 30, "other": 20}
    )
    ann_startup: dict[str, int] = field(
        default_factory=lambda: {"main/hist": 15, "main": 10, "other/hist": 10, "other": 8}
    )
    ann_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    ann_primary_seed: int = 1  # seed 0 runs the search; the primary model is the next seed
    lr_alphas: tuple[float, ...] = (0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)
    lr_degrees: tuple[int, ...] = (2, 3)
    final_every: int = 1
    n_boot: int = 2000
    calib_sim: int = 500
    calib_boot: int = 500
    workers: int = 6

    def ann_budget(self, scheme: str, fs: str) -> tuple[int, int]:
        """(trials, random start-up trials) of the ANN search for a scheme and feature set."""
        kind = "main" if scheme == "main" else "other"
        key = f"{kind}/hist" if fs == "hist" else kind
        return self.ann_trials[key], self.ann_startup[key]

    def as_dict(self) -> dict:
        out = asdict(self)
        out["screen_ann"] = self.screen_ann.as_dict()
        return out


def budget_settings(budget: Budget) -> dict:
    """The budget as it keys cached jobs: everything except the worker count."""
    out = budget.as_dict()
    out.pop("workers")
    return out


FULL = Budget(name="full")

QUICK = Budget(
    name="quick",
    selectable_w=(75.0, 150.0),
    diagnostic_w=(300.0,),
    screen_ann=AnnConfig(1, 8, "silu", 0.0, 1e-4, 5e-3, 2048, 2),
    screen_seeds=(0,),
    screen_svr_every=16,
    svr_grid={"C": [100.0], "gamma": [0.3, 1.0], "epsilon": [1.0]},
    svr_every=16,
    svr_full_every=8,
    svr_top=1,
    svr_extend=1,
    svr_audit_top=1,
    svr_audit_random=1,
    svr_curve_every=(32, 16),
    nystroem=(50,),
    ann_space={**ANN_SPACE, "n_layers": (1, 2), "width": (8, 16), "epochs": (1, 2)},
    ann_trials={"main/hist": 2, "main": 2, "other/hist": 2, "other": 2},
    ann_startup={"main/hist": 1, "main": 1, "other/hist": 1, "other": 1},
    ann_seeds=(0, 1, 2),
    lr_alphas=(0.0, 1.0),
    lr_degrees=(2,),
    final_every=16,
    n_boot=100,
    calib_sim=20,
    calib_boot=50,
    workers=3,
)
