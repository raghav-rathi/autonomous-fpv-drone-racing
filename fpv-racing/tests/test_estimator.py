"""The state estimator's belief about the next gate, on kinematic flights (`tests/kinematic.py`).

    .venv-sim/bin/python -m pytest tests -q        # CPU, no simulator needed, under a minute

The drone flies the right path whatever the estimator believes, so these tests see the estimator's logic alone.
The numbers in the comments are what the published configuration (v5) scores on the same flights.
"""

import dataclasses

import numpy as np
import pytest

import kinematic as K
from fpv import track
from fpv.perception.estimator import PRESETS, EstConfig

PUBLISHED = EstConfig(place_mem_w=0.3, rescue_after_next=False)  # estimator config of the published policy
V6 = dataclasses.replace(PUBLISHED, **PRESETS["v6"])
NOSE_DOWN = float(np.radians(10.0))  # the estimator starts level: a 10 deg tilt error at the first frame


def has_spell(mask, steps=15):
    """Per flight: is ``mask`` [T, N] true for ``steps`` frames in a row (0.3 s) somewhere?"""
    c = np.cumsum(np.concatenate([np.zeros((1, mask.shape[1])), mask], 0), 0)
    return ((c[steps:] - c[:-steps]) >= steps).any(0)


@pytest.fixture(scope="module")
def mixed_flights():
    """Six named layouts from every start gate, two gate-shift draws each, and 48 generated tracks."""
    named = [f for name in track.SCENARIOS for f in K.layout_flights(name, jitter=True, seed=11, repeats=2)]
    return named + K.random_flights(48, seed=5)


@pytest.fixture(scope="module")
def v6_noisy(mixed_flights):
    return K.fly(V6, mixed_flights, pitch=NOSE_DOWN, noise_px=0.15, miss_p=0.02, seed=3)


def test_v6_locks_within_five_frames(v6_noisy):
    assert v6_noisy["locked"][5:].all()


def test_v6_shows_the_next_gate_where_it_is(v6_noisy):
    pw = v6_noisy["pose_wrong"]
    assert pw.mean() < 0.015  # v5: 0.063
    assert has_spell(pw).mean() < 0.06  # v5: 0.30 of the flights have a 0.3 s spell


def test_v6_finds_the_tilt_in_the_first_frames(v6_noisy):
    assert v6_noisy["tilt_err"][5].mean() < 3.0  # v5: 9.7 deg after 5 frames, 5.2 deg after a second
    assert v6_noisy["tilt_err"][50].max() < 6.0


def test_v6_on_the_figure8_from_every_start_gate():
    """The figure-8 maps onto itself when turned by 180 deg (gates look the same from both sides) and each lobe
    onto itself when stepped by one gate. v5 from a start before G2 shows the next gate in the wrong place for
    7 s of a 9 s flight."""
    r = K.fly(V6, K.layout_flights("figure8"), pitch=NOSE_DOWN)
    assert (r["pose_wrong"].sum(0) * K.DT).max() < 0.3


def test_v6_does_not_take_the_figure8_for_its_half_turn_twin():
    """From a spawn in front of G1 or G4 the figure-8 and its copy turned by half a turn put gates in the same
    places, and the twin has the drone already past the gate it is flying at. The entry-side prior tells them
    apart: without it v6 shows the next gate in the wrong place for 5% of the first second of these flights (1%
    with it), and in closed loop loses 56 of 2,048 figure-8 flights."""
    flights = [f for f in K.layout_flights("figure8", n_gates=4, jitter=True, seed=7, repeats=24, spawn=True) if f["start"] in (0, 3)]
    r = K.fly(V6, flights, noise_px=0.15, miss_p=0.02, seed=3)
    assert r["pose_wrong"][:50].mean() < 0.025


def test_v6_does_not_leave_a_waiting_pilot_with_a_course_it_cannot_fly():
    """A policy that is shown gates it cannot make a course of holds position, and while it holds position nothing
    changes for the published estimator. Of these 192 starts held still for 3 s, v5 shows 4 a next gate that is
    only a list prediction and 15 a gate after next that is over a metre off for the whole time. v6 is right more
    often at the first look and, while the drone stands still, moves on to labellings it has not tried."""
    starts = [f for name in track.SCENARIOS for f in K.layout_flights(name, n_gates=2, jitter=True, seed=31, repeats=4, spawn=True)]
    r = K.fly(V6, K.hovering(starts + K.random_flights(48, seed=9, n_gates=2, spawn=True), 3.0), noise_px=0.15, miss_p=0.02, seed=2)
    after_next_off = r["after_next_err"] > 1.0
    half_second = 25  # before the first move to another labelling (stall_steps = 30)
    assert (~r["own_next"][half_second]).mean() <= 0.01
    assert r["pose_wrong"][half_second].mean() <= 0.01
    assert after_next_off[half_second].mean() <= 0.03  # v5: 17 of 192
    assert after_next_off[10:].all(0).mean() <= 0.01  # no start is left with a wrong gate after next for good


def test_default_options_keep_the_published_estimator():
    """Every v6 option is off by default; a default config must not carry any of them."""
    base = EstConfig()
    assert all(getattr(base, k) != v for k, v in PRESETS["v6"].items())
