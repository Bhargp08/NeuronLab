"""NL-03 red suite, fixed-step accuracy: Euler and RK4 numerical oracle (Issue #28).

Oracle literals come from the Opus mpmath/float64 verification (evidence bundle
NL03_opus_literal_evidence.txt). Display-rounded numbers in docstrings are NOT assertion
literals: assertions use the full-precision values named in each test.

Structure (binding, as in ``test_fhn_math_spec.py``): ``neuronlab.solvers`` is not imported at
module level; ``test_module_*`` tests use the ``euler`` / ``rk4`` fixtures
(``importlib.import_module``) and are red only because the module is missing (NL-04).
``test_reference_*`` tests check each literal against an independent inline reference (closed
form, amplification polynomial, exact ``fractions`` arithmetic, ``scipy``); they pass today.
The inline reference steppers below are oracle checks only, not a product solver.

Binding corrections to the owner spec: R1 uses 0.36787977441249843 (the 10-digit spec value is
off by 1.25e-11 > its 1e-12 tolerance); the harmonic-oscillator order is measured at t = 2 on the
infinity norm of the whole state (x alone at 2*pi superconverges to slope 4.996).
"""

import importlib
import math
from fractions import Fraction

import numpy as np
import pytest

HS = np.array([0.1, 0.05, 0.025, 0.0125])
E_INV = 0.36787944117144233  # e^-1 (float64)
TWO_PI = 2 * math.pi


@pytest.fixture
def euler():
    return importlib.import_module("neuronlab.solvers.euler").Euler()


@pytest.fixture
def rk4():
    return importlib.import_module("neuronlab.solvers.rk4").RK4()


# ----------------------------------------------------------------- problems / inline references


def decay(t, y):
    return -y


def oscillator(t, y):
    return np.array([y[1], -y[0]])


def stiff(t, y):
    return -1000.0 * y


TAU_M, TAU_S = 20.0, 5.0


def psp(t, y):
    """tau_m V' = -V + I, tau_s I' = -I (phase3 T-A7 analogue)."""
    return np.array([(-y[0] + y[1]) / TAU_M, -y[1] / TAU_S])


def psp_v_exact(t):
    return TAU_S / (TAU_M - TAU_S) * (math.exp(-t / TAU_M) - math.exp(-t / TAU_S))


def n_steps(span, dt):
    r = span / dt
    n = round(r)
    return n if abs(r - n) <= 1e-9 * max(1.0, r) else math.ceil(r)


def ref_euler_step(f, t, y, h):
    return y + h * f(t, y)


def ref_rk4_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h / 2, y + h / 2 * k1)
    k3 = f(t + h / 2, y + h / 2 * k2)
    k4 = f(t + h, y + h * k3)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def ref_final(step, f, span, y0, dt):
    """Nominal-dt steps, shortened last step landing exactly on t1 (Issue #28 decision D2)."""
    t0, t1 = span
    n = n_steps(t1 - t0, dt)
    y = np.array(y0, dtype=float)
    t = t0
    for k in range(n):
        if k < n - 1:
            h, t_next = dt, t0 + (k + 1) * dt
        else:
            h, t_next = t1 - t, t1
        y = step(f, t, y, h)
        t = t_next
    return y


def convergence_errors(solve_final, exact, hs=HS):
    """Return ``(hs, errs)`` arrays; reusable by NL-08 for order plots (no plotting here).

    ``solve_final(h)`` returns the final state; ``exact`` is the exact final state. The error
    is the infinity norm of the whole state difference.
    """
    errs = np.array([np.max(np.abs(np.atleast_1d(solve_final(h)) - exact)) for h in hs])
    return np.asarray(hs, dtype=float), errs


def order_slope(hs, errs):
    """Slope of the least-squares line through log|err| vs log h."""
    return float(np.polyfit(np.log(hs), np.log(np.abs(errs)), 1)[0])


def final_state(solver, f, span, y0, dt):
    return solver.solve(f, span, np.array(y0, dtype=float), dt=dt).y[-1]


# ----------------------------------------------------------------- E1 / R1 exponential decay


def test_module_euler_decay_h01(euler):
    """E1: Euler, y' = -y, y(0)=1, h=0.1, t=1 -> 0.9**10 = 0.3486784401 (abs 1e-10).

    Binding value 0.9**10 in full float precision (display 0.3486784401); error against
    e^-1 = 0.36787944117 is 0.0192010011.
    """
    y = final_state(euler, decay, (0.0, 1.0), [1.0], 0.1)
    assert y[0] == pytest.approx(0.9**10, abs=1e-10)
    assert abs(y[0] - E_INV) == pytest.approx(0.0192010010714423, abs=1e-10)


def test_reference_euler_decay_h01():
    """E1 reference: exact rational 9/10**10 and the inline Euler map agree with 0.3486784401."""
    exact = Fraction(9, 10) ** 10
    assert float(exact) == pytest.approx(0.3486784401, abs=1e-15)
    y = ref_final(ref_euler_step, decay, (0.0, 1.0), [1.0], 0.1)
    assert y[0] == pytest.approx(float(exact), abs=1e-14)
    assert abs(float(exact) - E_INV) == pytest.approx(0.0192010010714423, abs=1e-13)


def test_module_rk4_decay_h01(rk4):
    """R1: RK4, y' = -y, h=0.1, t=1 -> 0.36787977441249843 (abs 1e-12).

    Binding value (mpmath, (1 - h + h^2/2 - h^3/6 + h^4/24)**10) is 0.36787977441249843;
    the error against e^-1 is 3.33241056e-7. The owner-spec literal 0.3678797744 is a
    display rounding and is NOT used (it is off by 1.25e-11).
    """
    y = final_state(rk4, decay, (0.0, 1.0), [1.0], 0.1)
    assert y[0] == pytest.approx(0.36787977441249843, abs=1e-12)
    assert y[0] - E_INV == pytest.approx(3.33241056111806e-7, abs=1e-12)


def test_reference_rk4_decay_h01():
    """R1 reference: amplification polynomial; shows the 10-digit spec literal violates 1e-12."""
    h = 0.1
    amp = 1 - h + h**2 / 2 - h**3 / 6 + h**4 / 24
    assert amp**10 == pytest.approx(0.36787977441249843, abs=1e-15)
    y = ref_final(ref_rk4_step, decay, (0.0, 1.0), [1.0], 0.1)
    assert y[0] == pytest.approx(0.36787977441249843, abs=1e-15)
    assert abs(0.3678797744 - 0.36787977441249843) > 1e-12  # display rounding, 1.25e-11 off


# ----------------------------------------------------------------- E2 / R2 harmonic oscillator


def test_module_euler_oscillator_energy_growth(euler):
    """E2: Euler on x''=-x, (1,0), h=0.01, 628 steps on (0, 6.28) -> E/E0 = 1.0001**628.

    Binding value 1.064810511875203744 (mpmath; display 1.0648105119), abs 1e-5. The Euler map
    [[1,h],[-h,1]] multiplies E by 1 + h^2 every step.
    """
    res = euler.solve(oscillator, (0.0, 6.28), np.array([1.0, 0.0]), dt=0.01)
    assert len(res.t) == 629
    energy = float(res.y[-1] @ res.y[-1])
    assert energy == pytest.approx(1.064810511875203744, abs=1e-5)
    assert np.all(np.diff(np.einsum("ij,ij->i", res.y, res.y)) > 0)  # energy strictly grows


def test_reference_euler_oscillator_energy_growth():
    """E2 reference: exact (1 + h^2)^628 and the inline Euler map agree to ~1e-14."""
    exact = float(Fraction(10001, 10000) ** 628)
    assert exact == pytest.approx(1.064810511875203744, abs=1e-14)
    assert 1.0648105119 == pytest.approx(exact, abs=1e-9)  # display value only
    y = ref_final(ref_euler_step, oscillator, (0.0, 6.28), [1.0, 0.0], 0.01)
    assert float(y @ y) == pytest.approx(exact, abs=1e-12)


def test_module_rk4_oscillator_full_period(rk4):
    """R2: RK4, h=0.01, (0, 2*pi): |x - 1| < 1e-8 and |v| < 1e-8.

    Needs the end-point rule (shortened final step landing on 2*pi): mpmath gives
    x - 1 = -4.36e-12, v = 5.23e-10. Stopping at 6.28 would give -5.07e-6.
    """
    res = rk4.solve(oscillator, (0.0, TWO_PI), np.array([1.0, 0.0]), dt=0.01)
    assert res.t[-1] == TWO_PI
    x, v = res.y[-1]
    assert abs(x - 1.0) < 1e-8
    assert abs(v) < 1e-8
    assert x - 1.0 == pytest.approx(-4.361064e-12, abs=1e-13)
    assert v == pytest.approx(5.2331738e-10, abs=1e-13)


def test_reference_rk4_oscillator_full_period():
    """R2 reference: inline RK4 with the shortened final step meets 1e-8; stopping at 6.28 fails."""
    x, v = ref_final(ref_rk4_step, oscillator, (0.0, TWO_PI), [1.0, 0.0], 0.01)
    assert abs(x - 1.0) < 1e-8 and abs(v) < 1e-8
    assert x - 1.0 == pytest.approx(-4.361064e-12, abs=1e-13)
    assert v == pytest.approx(5.2331738e-10, abs=1e-13)
    x628, _ = ref_final(ref_rk4_step, oscillator, (0.0, 6.28), [1.0, 0.0], 0.01)
    assert x628 - 1.0 == pytest.approx(-5.0730927e-6, abs=1e-9)  # why the end-point rule matters


# ----------------------------------------------------------------- C1 / C2 / C3 convergence order


def _decay_errors(solver):
    exact = math.exp(-1.0)
    return convergence_errors(
        lambda h: final_state(solver, decay, (0.0, 1.0), [1.0], h)[0], exact
    )


def _oscillator_errors(solver):
    exact = np.array([math.cos(2.0), -math.sin(2.0)])
    return convergence_errors(lambda h: final_state(solver, oscillator, (0.0, 2.0), [1.0, 0.0], h), exact)


def test_module_euler_order_decay(euler):
    """C1: Euler order on y' = -y at t=1, h in {0.1, 0.05, 0.025, 0.0125}: slope 1.0 +- 0.1.

    Reference slope 1.0179 (mpmath and float64).
    """
    hs, errs = _decay_errors(euler)
    assert order_slope(hs, errs) == pytest.approx(1.0, abs=0.1)


def test_module_rk4_order_decay(rk4):
    """C1: RK4 order on y' = -y at t=1, same h grid: slope 4.0 +- 0.2. Reference 4.0346."""
    hs, errs = _decay_errors(rk4)
    assert order_slope(hs, errs) == pytest.approx(4.0, abs=0.2)
    assert errs[0] == pytest.approx(3.3324106e-7, rel=1e-3)  # h = 0.1 error, mpmath


def test_module_euler_order_oscillator(euler):
    """C2: Euler order on x''=-x at t=2 (infinity norm of (x, v)): slope 1.0 +- 0.1.

    Reference slope 1.0316. Measured at t = 2 (h grid divides 2 exactly), not 2*pi.
    """
    hs, errs = _oscillator_errors(euler)
    assert order_slope(hs, errs) == pytest.approx(1.0, abs=0.1)


def test_module_rk4_order_oscillator(rk4):
    """C2: RK4 order on x''=-x at t=2 (whole state, infinity norm): slope 4.0 +- 0.2.

    Reference slope 4.0139. x alone at 2*pi gives 4.996 (superconvergence) and would fail.
    """
    hs, errs = _oscillator_errors(rk4)
    assert order_slope(hs, errs) == pytest.approx(4.0, abs=0.2)


def test_reference_order_slopes():
    """C1/C2/C3 reference: inline steppers reproduce the verified slopes; helper shapes."""
    def run(step, f, span, y0):
        return lambda h: ref_final(step, f, span, y0, h)

    ex_decay = math.exp(-1.0)
    ex_osc = np.array([math.cos(2.0), -math.sin(2.0)])
    hs, errs = convergence_errors(lambda h: run(ref_euler_step, decay, (0.0, 1.0), [1.0])(h)[0], ex_decay)
    assert hs.shape == errs.shape == (4,)
    assert order_slope(hs, errs) == pytest.approx(1.0179, abs=1e-3)
    hs, errs = convergence_errors(lambda h: run(ref_rk4_step, decay, (0.0, 1.0), [1.0])(h)[0], ex_decay)
    assert order_slope(hs, errs) == pytest.approx(4.0346, abs=1e-3)
    hs, errs = convergence_errors(run(ref_euler_step, oscillator, (0.0, 2.0), [1.0, 0.0]), ex_osc)
    assert order_slope(hs, errs) == pytest.approx(1.0316, abs=1e-3)
    hs, errs = convergence_errors(run(ref_rk4_step, oscillator, (0.0, 2.0), [1.0, 0.0]), ex_osc)
    assert order_slope(hs, errs) == pytest.approx(4.0139, abs=1e-3)
    # x alone at 2*pi would give RK4 slope ~4.996, outside 4.0 +- 0.2 (why D3 uses t = 2, whole state)
    xs = [abs(ref_final(ref_rk4_step, oscillator, (0.0, TWO_PI), [1.0, 0.0], h)[0] - 1.0) for h in HS]
    assert order_slope(HS, np.array(xs)) > 4.2


# ----------------------------------------------------------------- G1 / G2 stiff guard


def test_module_euler_stiff_unstable(euler):
    """G1: Euler on y' = -1000y, h=0.003, (0, 0.3): 100 steps, factor 1 - 1000h = -2.

    Binding |y_end| = 2**100 (exact integer 1267650600228229401496703205376, display
    1.2676506e30), rel 1e-9; the sign alternates every step.
    """
    res = euler.solve(stiff, (0.0, 0.3), np.array([1.0]), dt=0.003)
    assert len(res.t) == 101
    y = res.y[:, 0]
    assert abs(y[-1]) == pytest.approx(float(2**100), rel=1e-9)
    assert np.all(y[:-1] * y[1:] < 0)  # sign alternates
    assert np.all(np.abs(y[1:]) > np.abs(y[:-1]))  # |y| grows


def test_module_euler_stiff_stable_below_bound(euler):
    """G2: same with h=0.0019, (0, 0.38): 200 steps, factor -0.9 (below the 2/1000 bound).

    Binding |y_end| = 0.9**200 = 7.055079108655413e-10 (exact rational (9/10)**200; display
    7.0551e-10), rel 1e-9; |y| strictly decreases. h = 0.002 (factor exactly -1) is not tested.
    """
    res = euler.solve(stiff, (0.0, 0.38), np.array([1.0]), dt=0.0019)
    assert len(res.t) == 201
    y = res.y[:, 0]
    assert abs(y[-1]) == pytest.approx(float(Fraction(9, 10) ** 200), rel=1e-9)
    assert np.all(np.abs(y[1:]) < np.abs(y[:-1]))


def test_reference_stiff_guard():
    """G1/G2 reference: exact integer/rational powers and the inline Euler map."""
    assert float(2**100) == pytest.approx(1.2676506002282294e30, rel=1e-15)
    assert float(Fraction(9, 10) ** 200) == pytest.approx(7.055079108655413e-10, rel=1e-12)
    assert 1.0 - 1000 * 0.003 == pytest.approx(-2.0, abs=1e-12)
    assert 1.0 - 1000 * 0.0019 == pytest.approx(-0.9, abs=1e-12)
    y1 = ref_final(ref_euler_step, stiff, (0.0, 0.3), [1.0], 0.003)[0]
    assert abs(y1) == pytest.approx(float(2**100), rel=1e-9)
    y2 = ref_final(ref_euler_step, stiff, (0.0, 0.38), [1.0], 0.0019)[0]
    assert abs(y2) == pytest.approx(float(Fraction(9, 10) ** 200), rel=1e-9)
    assert 0.0019 < 2 / 1000 < 0.003


# ----------------------------------------------------------------- P1 phase3 T-A7 analogue


def test_module_rk4_psp(rk4):
    """P1: RK4, dt=0.01, V(10) = 0.157065125492 within 1e-6 (closed form, mpmath)."""
    v = final_state(rk4, psp, (0.0, 10.0), [0.0, 1.0], 0.01)[0]
    assert v == pytest.approx(0.157065125492, abs=1e-6)


def test_module_euler_psp(euler):
    """P1: Euler error at dt=0.01 is < 1e-3 (float64 6.497e-5); dt 0.01 -> 0.001 ratio in [8, 12].

    Reference ratio 10.003 (first-order convergence).
    """
    err = {
        dt: abs(final_state(euler, psp, (0.0, 10.0), [0.0, 1.0], dt)[0] - psp_v_exact(10.0))
        for dt in (0.01, 0.001)
    }
    assert err[0.01] < 1e-3
    assert 8.0 <= err[0.01] / err[0.001] <= 12.0


def test_reference_psp_closed_form():
    """P1 reference: closed form 0.157065125492 and inline-stepper errors."""
    assert psp_v_exact(10.0) == pytest.approx(0.157065125492, abs=1e-12)
    assert ref_final(ref_rk4_step, psp, (0.0, 10.0), [0.0, 1.0], 0.01)[0] == pytest.approx(
        psp_v_exact(10.0), abs=1e-12
    )
    e1 = abs(ref_final(ref_euler_step, psp, (0.0, 10.0), [0.0, 1.0], 0.01)[0] - psp_v_exact(10.0))
    e2 = abs(ref_final(ref_euler_step, psp, (0.0, 10.0), [0.0, 1.0], 0.001)[0] - psp_v_exact(10.0))
    assert e1 == pytest.approx(6.497463911933621e-05, rel=1e-6)
    assert e1 / e2 == pytest.approx(10.003, abs=1e-3)
