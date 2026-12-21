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
    monkeypatch.setattr(edr_bridge, "_low_since", None)
    monkeypatch.setattr(edr_bridge, "_low_readings", [])


def _feed(potential, readings, t0=0.0, dt=0.5):
    """The headroom after each live reading, polled every ``dt`` seconds."""
    return [edr_bridge._headroom_from(_Screen(potential, c), now=t0 + i * dt)[0]
            for i, c in enumerate(readings)]


def test_live_value_wins_over_a_fixed_potential():
    # a Studio Display XDR: potential pinned at 16, ~7x actually delivered; the
    # live value is followed once it has stayed below for LOWER_AFTER_S
    assert _feed(16.0, [7.25, 7.25, 7.25])[-1] == 7.25


def test_nothing_in_edr_yet_falls_back_to_the_safe_cap():
    # the potential (16) is a stated maximum, not a measurement
    assert edr_bridge._headroom_from(_Screen(16.0, 1.0))[0] == edr_bridge.SAFE_CAP


def test_a_live_value_at_the_stated_maximum_is_capped():
    # an XDR reported 16x live while delivering 4 to 5x
    assert _feed(16.0, [16.0, 16.0, 16.0]) == [edr_bridge.SAFE_CAP] * 3


def test_a_small_potential_is_used_as_is():
    assert edr_bridge._headroom_from(_Screen(2.5, 2.5))[0] == 2.5


def test_after_edr_was_seen_the_last_live_value_is_kept():
    _feed(16.0, [2.1, 2.1, 2.1])                        # max brightness: little headroom
    assert edr_bridge._headroom_from(_Screen(16.0, 1.0), now=1.5)[0] == 2.1


def test_a_ramp_after_a_theme_switch_does_not_pull_the_headroom_down():
    # settled at 7x; the HDR layer is rebuilt (1.0), then macOS ramps back up.
    # Taking the mid-ramp 1.3x would make the page ask for 1.3x and stay there.
    _feed(16.0, [7.0, 7.0, 7.0])
    assert _feed(16.0, [1.0, 1.3, 4.0, 7.0, 7.0], t0=1.5) == [7.0] * 5


def test_a_steady_lower_value_is_followed_and_a_higher_one_at_once():
    _feed(16.0, [7.0, 7.0, 7.0])
    assert _feed(16.0, [4.0, 4.0, 4.0, 4.0], t0=1.5) == [7.0, 7.0, 4.0, 4.0]
    assert _feed(16.0, [6.0], t0=3.5) == [6.0]


def test_never_above_the_potential():
    assert edr_bridge._headroom_from(_Screen(4.0, 6.0))[0] == 4.0


def test_a_jittering_limit_is_followed_down():
    # an XDR's live value moves with the content: never two equal readings.
    # The page must still come down from the potential (else everything above
    # the display's ~7x clips), to the highest reading of the last second.
    out = _feed(16.0, [7.25, 6.9, 7.3, 7.0, 7.1])
    assert out[:2] == [edr_bridge.SAFE_CAP] * 2
    assert out[2] == 7.3


def test_a_slow_ramp_is_not_cut_short():
    # a ramp that takes longer than LOWER_AFTER_S keeps rising: no lowering
    _feed(16.0, [7.0, 7.0, 7.0])
    assert _feed(16.0, [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.0], t0=1.5) == [7.0] * 7
