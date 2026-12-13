import numpy as np
import pytest

from dormand import solve


def fall(t, y):
    return [y[1], -9.81]


def test_terminal_event_finds_ground_hit():
    def ground(t, y):
        return y[0]
    ground.terminal, ground.direction = True, -1
    sol = solve(fall, (0, 10), [10.0, 0.0], events=ground, rtol=1e-9, atol=1e-12)
    expected = np.sqrt(2 * 10 / 9.81)
    assert sol.message == "terminated by event"
    assert sol.t[-1] == pytest.approx(expected, abs=1e-6)
    assert sol.t_events[0][0] == pytest.approx(expected, abs=1e-6)
    assert sol.y_events[0][0, 0] == pytest.approx(0.0, abs=1e-5)


def test_non_terminal_events_count_every_crossing():
    def zero(t, y):
        return y[0]
    sol = solve(lambda t, y: [y[1], -y[0]], (0, 10), [1.0, 0.0],
                events=zero, rtol=1e-9, atol=1e-12)
    assert len(sol.t_events[0]) == 3
    assert sol.t_events[0] == pytest.approx(np.pi / 2 + np.pi * np.arange(3), abs=1e-6)
    assert sol.t[-1] == 10


def test_direction_filter():
    def up(t, y):
        return y[0]
    up.direction = +1
    sol = solve(lambda t, y: [y[1], -y[0]], (0, 10), [1.0, 0.0], events=up,
                rtol=1e-9, atol=1e-12)
    assert sol.t_events[0] == pytest.approx([3 * np.pi / 2], abs=1e-6)


def test_events_rejected_for_other_methods():
    with pytest.raises(ValueError):
        solve(fall, (0, 1), [1.0, 0.0], method="rk4", h=0.1, events=lambda t, y: y[0])