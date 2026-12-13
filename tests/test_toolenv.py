"""toolenv: soc-manim's argument rewrite (render calls get --silent) and the version fingerprint."""

import pytest

from soc_estimation import toolenv
from soc_estimation.toolenv import manim_args


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["render", "-qk", "s.py", "S"], ["render", "--silent", "-qk", "s.py", "S"]),
        (["-qk", "-c", "m", "s.py", "S"], ["render", "--silent", "-qk", "-c", "m", "s.py", "S"]),
        (["s.py", "S"], ["render", "--silent", "s.py", "S"]),
        (["--hide-splash", "s.py", "S"], ["--hide-splash", "render", "--silent", "s.py", "S"]),
        (["cache", "clear", "s.py"], ["cache", "clear", "s.py"]),
        (["cfg", "show"], ["cfg", "show"]),
        (["--version"], ["--version"]),
        (["--help"], ["--help"]),
        ([], []),
    ],
)
def test_manim_args(args, expected):
    assert manim_args(args) == expected


def test_fingerprint_names_every_library_the_s2_results_depend_on():
    info = toolenv.fingerprint()
    for dist in ("numpy", "scipy", "pandas", "pyarrow", "scikit-learn", "torch", "optuna"):
        assert dist in info, dist
