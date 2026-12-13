"""Window-length selection (decision D27): paired one-standard-error rule over folds."""

import pandas as pd
import pytest

from soc_estimation.models.screen import choose_window


def table(scores: dict[float, list[float]], diagnostic: tuple[float, ...] = ()) -> pd.DataFrame:
    """Screen rows whose RMSE ratio to the instantaneous inputs is ``scores[W][fold]``.

    One model, so the score of a fold is its own ratio; the instantaneous rows have RMSE 1.
    """
    rows = []
    for w, per_fold in {0.0: [1.0] * len(next(iter(scores.values()))), **scores}.items():
        for fold, value in enumerate(per_fold):
            rows.append(
                {
                    "window_s": w,
                    "selectable": w not in diagnostic,
                    "model": "LR",
                    "fold": fold,
                    "rmse_late": value,
                }
            )
    return pd.DataFrame(rows)


def test_the_best_window_wins_when_it_is_clearly_better():
    t = table({75.0: [0.9, 0.9, 0.9, 0.9], 300.0: [0.5, 0.52, 0.48, 0.5]})
    assert choose_window(t)[0] == 300.0


def test_a_shorter_window_within_one_standard_error_is_preferred():
    # 600 s is best on average but beats 300 s by less than the spread of the fold differences
    t = table({300.0: [0.50, 0.52, 0.47, 0.51], 600.0: [0.49, 0.50, 0.49, 0.49]})
    w, details = choose_window(t)
    assert w == 300.0
    assert details["best_window_s"] == 600.0


def test_diagnostic_windows_are_never_chosen():
    t = table({300.0: [0.6] * 4, 1200.0: [0.2, 0.21, 0.19, 0.2]}, diagnostic=(1200.0,))
    assert choose_window(t)[0] == 300.0


def test_a_single_fold_takes_the_lowest_score():
    t = table({150.0: [0.7], 300.0: [0.69]})
    w, details = choose_window(t)
    assert w == 300.0
    assert details["rule"] == "argmin (one fold)"


def test_scores_average_the_ratios_of_several_models():
    rows = []
    for model, inst, w300 in (("LR", 6.0, 3.0), ("ANN", 4.0, 3.6)):
        for fold in range(4):
            rows.append(
                {
                    "window_s": 0.0,
                    "selectable": True,
                    "model": model,
                    "fold": fold,
                    "rmse_late": inst,
                }
            )
            rows.append(
                {
                    "window_s": 300.0,
                    "selectable": True,
                    "model": model,
                    "fold": fold,
                    "rmse_late": w300,
                }
            )
    w, details = choose_window(pd.DataFrame(rows))
    assert w == 300.0
    assert details["scores"]["300"] == pytest.approx((0.5 + 0.9) / 2)
