"""Problems shared by the RK45 baseline generator and the NL-05 tests (no solver imports)."""

import math

import numpy as np


def decay(t, y):
    return -y


def oscillator(t, y):
    return np.array([y[1], -y[0]])


def ramp(t, y):
    return np.ones_like(y)


def stiffish(t, y):
    """Fast transient from a tiny initial step: forces rejected steps."""
    return np.array([-50.0 * (y[0] - math.cos(t))])


def logistic(t, y):
    return y * (1.0 - y)


# name -> (f, t_span, y0, solve options)
CASES = {
    "decay": (decay, (0.0, 1.0), [1.0], {"rtol": 1e-8, "atol": 1e-10}),
    "oscillator": (oscillator, (0.0, 2 * math.pi), [1.0, 0.0], {"rtol": 1e-8, "atol": 1e-10}),
    "ramp": (ramp, (0.0, 1.0), [0.0], {}),
    "stiffish": (stiffish, (0.0, 2.0), [0.0], {"rtol": 1e-6, "atol": 1e-9}),
    "logistic": (logistic, (0.0, 10.0), [0.01], {"rtol": 1e-7, "atol": 1e-10}),
}
