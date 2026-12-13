"""Feed-forward neural network (multilayer perceptron) in PyTorch (decision D34).

Architecture: ``n_layers`` hidden layers of one shared width, each a linear map, an activation
(tanh, ReLU or SiLU) and dropout, then one linear output. Inputs and target are standardized
with the training rows' mean and standard deviation; the loss is the mean squared error.

Regularization: AdamW weight decay, dropout, and a fixed epoch budget with a cosine learning
rate decay to zero. There is no early stopping on validation data: the number of epochs is a
hyperparameter chosen by cross-validation, and the final fit on the whole pool uses the same
number of epochs. The validation RMSE logged after every epoch (``curve``) only draws the
learning curves.

Determinism: four CPU threads (the timing pilot gave bit-identical weights with one and with
four), deterministic algorithms, the weights drawn after ``torch.manual_seed(seed)`` and the
batches shuffled by a generator seeded with ``seed + 1``. The learning curve is logged every
ceil(epochs / 100) epochs and at the last epoch.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

ACTIVATIONS: dict[str, type[nn.Module]] = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU}
THREADS = 4
CURVE_POINTS = 100


def torch_setup(threads: int = THREADS) -> None:
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


@dataclass(frozen=True)
class AnnConfig:
    n_layers: int
    width: int
    activation: str
    dropout: float
    weight_decay: float
    lr: float
    batch_size: int
    epochs: int

    def as_dict(self) -> dict:
        return asdict(self)


def _rmse(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.clip(pred, 0.0, 100.0) - y) ** 2)))


class AnnModel:
    """An MLP regressor with ``fit`` and ``predict`` like a scikit-learn estimator."""

    def __init__(self, config: AnnConfig, seed: int = 0) -> None:
        self.config = config
        self.seed = seed
        self.curve: list[dict[str, float]] = []

    def build(self, n_inputs: int) -> nn.Sequential:
        c = self.config
        layers: list[nn.Module] = []
        d = n_inputs
        for _ in range(c.n_layers):
            layers += [nn.Linear(d, c.width), ACTIVATIONS[c.activation]()]
            if c.dropout > 0:
                layers.append(nn.Dropout(c.dropout))
            d = c.width
        layers.append(nn.Linear(d, 1))
        return nn.Sequential(*layers)

    def _inputs(self, x: np.ndarray) -> torch.Tensor:
        return torch.tensor(
            (np.asarray(x, dtype=float) - self.x_mean) / self.x_std, dtype=torch.float32
        )

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> AnnModel:
        torch_setup()
        c = self.config
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        self.x_mean = x.mean(axis=0)
        std = x.std(axis=0)
        self.x_std = np.where(std > 0, std, 1.0)
        self.y_mean, self.y_std = float(y.mean()), float(y.std()) or 1.0
        xt = self._inputs(x)
        yt = torch.tensor((y - self.y_mean) / self.y_std, dtype=torch.float32).unsqueeze(1)
        torch.manual_seed(self.seed)
        self.net = self.build(x.shape[1])
        order = torch.Generator().manual_seed(self.seed + 1)
        opt = torch.optim.AdamW(self.net.parameters(), lr=c.lr, weight_decay=c.weight_decay)
        steps = c.epochs * math.ceil(len(xt) / c.batch_size)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        self.curve = []
        every = math.ceil(c.epochs / CURVE_POINTS)
        for epoch in range(c.epochs):
            self.net.train()
            perm = torch.randperm(len(xt), generator=order)
            for start in range(0, len(xt), c.batch_size):
                batch = perm[start : start + c.batch_size]
                opt.zero_grad()
                nn.functional.mse_loss(self.net(xt[batch]), yt[batch]).backward()
                opt.step()
                sched.step()
            if (epoch + 1) % every and epoch + 1 != c.epochs:
                continue
            point = {"epoch": epoch + 1, "train_rmse": _rmse(self.predict(x), y)}
            if x_val is not None and y_val is not None:
                point["val_rmse"] = _rmse(self.predict(x_val), np.asarray(y_val, dtype=float))
            self.curve.append(point)
        self.net.eval()
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            out = self.net(self._inputs(x)).numpy()[:, 0].astype(float)
        return out * self.y_std + self.y_mean

    def state(self) -> dict:
        return {
            "config": self.config.as_dict(),
            "seed": self.seed,
            "x_mean": torch.tensor(self.x_mean, dtype=torch.float64),
            "x_std": torch.tensor(self.x_std, dtype=torch.float64),
            "y_mean": self.y_mean,
            "y_std": self.y_std,
            "n_inputs": int(len(self.x_mean)),
            "weights": self.net.state_dict(),
        }

    @classmethod
    def from_state(cls, state: dict) -> AnnModel:
        model = cls(AnnConfig(**state["config"]), seed=int(state["seed"]))
        model.x_mean = state["x_mean"].numpy()
        model.x_std = state["x_std"].numpy()
        model.y_mean, model.y_std = float(state["y_mean"]), float(state["y_std"])
        model.net = model.build(int(state["n_inputs"]))
        model.net.load_state_dict(state["weights"])
        model.net.eval()
        return model
