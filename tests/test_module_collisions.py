"""Regression test: no submodule shadows a same-named public callable.

The check itself lives in :mod:`ocdkit.testing.collisions` so downstream
packages (e.g. omnipose) can opt in with the same one-liner — see
their respective ``tests/test_module_collisions.py``.
"""
import ocdkit
from ocdkit.testing import make_module_collision_test

test_no_module_callable_collisions = make_module_collision_test(ocdkit)


def test_a_module_wins_over_a_function_of_another_package():
    """``segmentation/njit.py`` imports ``numba.njit``: the name still means the module, whatever is loaded first."""
    import subprocess
    import sys
    code = "from ocdkit.segmentation import njit; assert hasattr(njit, 'candidate_cleanup_idx'), njit"
    subprocess.run([sys.executable, "-c", code], check=True)
