"""Linear regression, the interpretable baseline (decision D32).

SOC is modelled as a weighted sum of the standardized inputs. ``alpha = 0`` is ordinary least
squares; a positive alpha is ridge regression, which shrinks the weights. The model stays
linear in the inputs on purpose: it shows how much of SOC a straight-line relation explains,
and its coefficients can be read directly.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ALPHAS = (0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)


def make_linear(alpha: float) -> Pipeline:
    reg = LinearRegression() if alpha == 0 else Ridge(alpha=alpha, solver="cholesky")
    return Pipeline([("scale", StandardScaler()), ("reg", reg)])


def standardized_coefficients(model: Pipeline) -> np.ndarray:
    """Weights on the standardized inputs: % SOC per standard deviation of each input."""
    return np.asarray(model.named_steps["reg"].coef_, dtype=float)


def raw_coefficients(model: Pipeline) -> np.ndarray:
    """Weights in the inputs' own units (% SOC per V, per °C …)."""
    scale = np.asarray(model.named_steps["scale"].scale_, dtype=float)
    return standardized_coefficients(model) / scale
