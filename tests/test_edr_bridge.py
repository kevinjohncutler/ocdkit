"""Which EDR headroom the viewer renders up to (viewer/edr_bridge.py)."""
import pytest

from ocdkit.viewer import edr_bridge


class _Screen:
    def __init__(self, potential, current):
        self.p, self.c = potential, current

    def maximumPotentialExtendedDynamicRangeColorComponentValue(self):
        return self.p

    def maximumExtendedDynamicRangeColorComponentValue(self):
        return self.c


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(edr_bridge, "_last_live", None)


def test_live_value_wins_over_a_fixed_potential():
    # a Studio Display XDR: potential pinned at 16, ~7x actually delivered
    assert edr_bridge._headroom_from(_Screen(16.0, 7.25))[0] == 7.25


def test_nothing_in_edr_yet_falls_back_to_the_potential():
    assert edr_bridge._headroom_from(_Screen(16.0, 1.0))[0] == 16.0


def test_after_edr_was_seen_the_last_live_value_is_kept():
    edr_bridge._headroom_from(_Screen(16.0, 2.1))      # max brightness: little headroom
    assert edr_bridge._headroom_from(_Screen(16.0, 1.0))[0] == 2.1


def test_never_above_the_potential():
    assert edr_bridge._headroom_from(_Screen(4.0, 6.0))[0] == 4.0
