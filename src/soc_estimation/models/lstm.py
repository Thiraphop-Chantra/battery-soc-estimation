"""Long short-term memory network (LSTM) regressor in PyTorch (S3, decision D38).

Input: one window of V and T per row, (rows × steps × signals), oldest step first, as
``features.history_grid`` builds it. Each signal is standardized with the training rows' mean and
standard deviation over every step, so a step is scaled the same wherever it sits in the window;
the target is standardized too, and the loss is the mean squared error.

Architecture: ``n_layers`` single-layer LSTMs of one width stacked by hand, dropout on each
layer's output, and a linear map from the last step's hidden state to one output. The layers are
stacked by hand because ``nn.LSTM``'s own dropout between layers draws its masks from torch's
global generator.

Training follows the ANN (``ann.AnnModel``): AdamW, a cosine decay of the learning rate to zero
over every step, a fixed epoch budget chosen by cross-validation and no early stopping. Two
standard recurrent-network settings are fixed, not searched: gradients are clipped to norm
``GRAD_CLIP``, and each forget gate starts with bias ``FORGET_BIAS`` = 1 (input-to-hidden bias; the
hidden-to-hidden one starts at 0); every other weight starts as PyTorch's default, uniform in
±1/√hidden. The curve is logged every ceil(epochs / 25) epochs and at the last: the validation
RMSE on every validation row and the training RMSE on every 4th training row
(``train_rmse_sub4``), in the fits that are given validation rows. It only draws the learning
curves, and the pilot on the real folds measured each logged point at 28 % of an epoch, so 25
points (the ANN logs up to 100) keep the cost under 7 % from 100 epochs on
(docs/evidence/s3-timing-pilot.md); the seed reruns and the final fits log none.

Determinism: every random draw comes from the model's own generators (weights: ``seed``, batch
order: ``seed + 1``, dropout: ``seed + 2``); the layers are created on the meta device and filled
from the weight generator, so torch's global generator is never touched, and fits running in
parallel threads give the same weights as fits run one after another. Every fit and prediction
runs on one intra-op thread with deterministic algorithms: an LSTM of this size gains nothing
from more threads, and the folds of a search run in parallel Python threads instead.
Predictions are made in chunks of ``PREDICT_CHUNK`` rows without gradients; float32 products
round differently with the number of rows in a batch (by about 1e-6 % SOC), so predictions that
must match exactly across runs are made one cycle at a time (``infer.predict_by_cycle``).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import cast

import numpy as np
import torch
from torch import nn

GRAD_CLIP = 1.0
FORGET_BIAS = 1.0
PREDICT_CHUNK = 4096
CURVE_POINTS = 25
TRAIN_CURVE_EVERY = 4


def lstm_setup() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


@dataclass(frozen=True)
class LstmConfig:
    n_layers: int
    hidden: int
    dropout: float
    weight_decay: float
    lr: float
    batch_size: int
    epochs: int

    def as_dict(self) -> dict:
        return asdict(self)


def _rmse(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.clip(pred, 0.0, 100.0) - y) ** 2)))


class StackedLstm(nn.Module):
    """Single-layer LSTMs in sequence and a linear head on the last step."""

    def __init__(self, n_signals: int, config: LstmConfig) -> None:
        super().__init__()
        h = config.hidden
        with torch.device("meta"):
            self.layers = nn.ModuleList(
                nn.LSTM(n_signals if i == 0 else h, h, batch_first=True)
                for i in range(config.n_layers)
            )
            self.head = nn.Linear(h, 1)
        self.to_empty(device="cpu")
        self.dropout = config.dropout

    def initialize(self, generator: torch.Generator) -> None:
        h = self.head.in_features
        bound = 1.0 / math.sqrt(h)
        with torch.no_grad():
            for layer in self.layers:
                for p in layer.parameters():
                    p.uniform_(-bound, bound, generator=generator)
                # gate order: input, forget, cell, output
                cast(torch.Tensor, layer.bias_ih_l0)[h : 2 * h] = FORGET_BIAS
                cast(torch.Tensor, layer.bias_hh_l0)[h : 2 * h] = 0.0
            self.head.weight.uniform_(-bound, bound, generator=generator)
            self.head.bias.uniform_(-bound, bound, generator=generator)

    def _drop(self, h: torch.Tensor, masks: torch.Generator | None) -> torch.Tensor:
        if masks is None or self.dropout <= 0:
            return h
        keep = 1.0 - self.dropout
        return h * torch.empty_like(h).bernoulli_(keep, generator=masks) / keep

    def forward(self, x: torch.Tensor, masks: torch.Generator | None = None) -> torch.Tensor:
        """Masks come from ``masks`` in training; without a generator there is no dropout."""
        h = x
        for i, layer in enumerate(self.layers):
            h, _ = layer(h)
            if i < len(self.layers) - 1:
                h = self._drop(h, masks)
        return self.head(self._drop(h[:, -1, :], masks))


class LstmModel:
    """An LSTM regressor with ``fit`` and ``predict`` like ``AnnModel``."""

    def __init__(self, config: LstmConfig, seed: int = 0) -> None:
        self.config = config
        self.seed = seed
        self.curve: list[dict[str, float]] = []

    def build(self, n_signals: int) -> StackedLstm:
        net = StackedLstm(n_signals, self.config)
        net.initialize(torch.Generator().manual_seed(self.seed))
        return net

    @property
    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    def _inputs(self, x: np.ndarray) -> torch.Tensor:
        z = (np.asarray(x, dtype=float) - self.x_mean) / self.x_std
        return torch.tensor(z, dtype=torch.float32)

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> LstmModel:
        lstm_setup()
        c = self.config
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if x.ndim != 3:
            raise ValueError(f"LSTM inputs must be (rows, steps, signals), got shape {x.shape}")
        self.x_mean = x.mean(axis=(0, 1))
        std = x.std(axis=(0, 1))
        self.x_std = np.where(std > 0, std, 1.0)
        self.y_mean, self.y_std = float(y.mean()), float(y.std()) or 1.0
        xt = self._inputs(x)
        yt = torch.tensor((y - self.y_mean) / self.y_std, dtype=torch.float32).unsqueeze(1)
        self.net = self.build(x.shape[2])
        order = torch.Generator().manual_seed(self.seed + 1)
        masks = torch.Generator().manual_seed(self.seed + 2)
        opt = torch.optim.AdamW(self.net.parameters(), lr=c.lr, weight_decay=c.weight_decay)
        steps = c.epochs * math.ceil(len(xt) / c.batch_size)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        self.curve = []
        every = math.ceil(c.epochs / CURVE_POINTS)
        sub = slice(None, None, TRAIN_CURVE_EVERY)
        for epoch in range(c.epochs):
            perm = torch.randperm(len(xt), generator=order)
            for start in range(0, len(xt), c.batch_size):
                batch = perm[start : start + c.batch_size]
                opt.zero_grad()
                nn.functional.mse_loss(self.net(xt[batch], masks), yt[batch]).backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), GRAD_CLIP)
                opt.step()
                sched.step()
            if x_val is None or y_val is None or ((epoch + 1) % every and epoch + 1 != c.epochs):
                continue
            point = {"epoch": epoch + 1, "train_rmse_sub4": _rmse(self.predict(x[sub]), y[sub])}
            point["val_rmse"] = _rmse(self.predict(x_val), np.asarray(y_val, dtype=float))
            self.curve.append(point)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        lstm_setup()
        x = np.asarray(x, dtype=float)
        out = np.empty(len(x))
        with torch.inference_mode():
            for start in range(0, len(x), PREDICT_CHUNK):
                chunk = self._inputs(x[start : start + PREDICT_CHUNK])
                out[start : start + len(chunk)] = self.net(chunk).numpy()[:, 0]
        return out * self.y_std + self.y_mean

    def state(self) -> dict:
        return {
            "config": self.config.as_dict(),
            "seed": self.seed,
            "x_mean": torch.tensor(self.x_mean, dtype=torch.float64),
            "x_std": torch.tensor(self.x_std, dtype=torch.float64),
            "y_mean": self.y_mean,
            "y_std": self.y_std,
            "n_signals": int(len(self.x_mean)),
            "weights": self.net.state_dict(),
        }

    @classmethod
    def from_state(cls, state: dict) -> LstmModel:
        model = cls(LstmConfig(**state["config"]), seed=int(state["seed"]))
        model.x_mean = state["x_mean"].numpy()
        model.x_std = state["x_std"].numpy()
        model.y_mean, model.y_std = float(state["y_mean"]), float(state["y_std"])
        model.net = StackedLstm(int(state["n_signals"]), model.config)
        model.net.load_state_dict(state["weights"])
        return model
