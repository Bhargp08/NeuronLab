"""NL-02 red suite: FitzHugh-Nagumo (FHN) math-spec oracle (Issue #27, revision 25a5632d).

Oracle literals come from the Opus opening check (mpmath, 50 digits; evidence bundle
NL02_math_evidence.txt and addendum). Tolerances are the Issue's assertion bounds.

Structure (binding for the red step):

* ``neuronlab.models.fhn_math`` is **not** imported at module level. Module-dependent
  tests get it through the ``fhn`` fixture (``importlib.import_module``), so the file
  collects while the module is missing and every case is listed individually.
* ``test_module_*`` exercise the module (oracle items 1-8 and 12-15, plus the module sides
  of items 9-11).
* ``test_reference_*`` check the same oracle literals against independent references
  (``numpy.roots``, ``scipy.optimize.brentq``, a generic numerical Kuznetsov first
  Lyapunov coefficient, DOP853 and an inline forward-Euler map) and need no module.

Rigorous analytic checks and finite-horizon empirical checks are labelled as such; an
empirical result is an observed outcome over a stated horizon and start point, never a
proof. The inline forward-Euler map is an oracle check only, not a product solver.
"""

import importlib
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from neuronlab.models import params as repo_params

A, B, EPS = (repo_params.FITZHUGH_NAGUMO_MODERN[k] for k in ("a", "b", "epsilon"))
I_REST = 0.0
I_CYCLE = repo_params.FITZHUGH_NAGUMO_MODERN["I"]  # 0.5, spec section 9 limit-cycle current
EULER_DT_CAP = 0.01  # spec section 8.1 accuracy cap; the module's constant must equal it
BAUTIN_B = 0.510421191718201  # 2b - 1 - eps*b^2 = 0 at eps = 0.08
CANDIDATE_STATUS = "Hopf candidate (l1 = 0, higher-order analysis required)"
NONDEGENERATE_STATUS = "nondegenerate Hopf"


@pytest.fixture
def fhn():
    return importlib.import_module("neuronlab.models.fhn_math")


@pytest.fixture
def P(fhn):
    return fhn.FHNParams(a=A, b=B, epsilon=EPS)


# ---------------------------------------------------------------------------------------
# Independent reference helpers (no module needed)
# ---------------------------------------------------------------------------------------


def np_equilibria(a, b, current):
    """Real roots of phi(v) = -v^3/3 + (1 - 1/b) v + (I - a/b), sorted, via numpy.roots."""
    roots = np.roots([-1.0 / 3.0, 0.0, 1.0 - 1.0 / b, current - a / b])
    return sorted(r.real for r in roots if abs(r.imag) < 1e-7)


def np_jacobian(v, a=A, b=B, eps=EPS, form="A"):
    j = np.array([[1.0 - v * v, -1.0], [eps, -eps * b]])
    return j / eps if form == "B" else j


def np_trace_det(v, eps=EPS, b=B):
    return 1.0 - v * v - eps * b, eps * (1.0 - b + b * v * v)


def np_euler_bound(eigs):
    if any(z.real >= 0 for z in eigs):
        return None
    return min(-2.0 * z.real / abs(z) ** 2 for z in eigs)


def discriminant(a, b, current):
    """Delta = -4 p^3 - 27 q^2 for v^3 + p v + q = 0 (spec section 5.2)."""
    p = 3.0 * (1.0 - b) / b
    q = 3.0 * (a - b * current) / b
    return -4.0 * p**3 - 27.0 * q**2


def l1_generic(a, b, eps):
    """Generic numerical Kuznetsov first Lyapunov coefficient, |q| = 1, <p, q> = 1."""
    v_h = -math.sqrt(1.0 - eps * b)
    jac = np.array([[1.0 - v_h**2, -1.0], [eps, -eps * b]])
    ev, vecs = np.linalg.eig(jac)
    k = int(np.argmax(ev.imag))
    omega = ev[k].imag
    q = vecs[:, k] / np.linalg.norm(vecs[:, k])
    ev_t, w = np.linalg.eig(jac.T)
    p = w[:, int(np.argmin(ev_t.imag))]
    p = p / np.conj(np.vdot(p, q))

    def bilinear(x, y):
        return np.array([-2.0 * v_h * x[0] * y[0], 0.0])

    def trilinear(x, y, z):
        return np.array([-2.0 * x[0] * y[0] * z[0], 0.0])

    t = (
        np.vdot(p, trilinear(q, q, np.conj(q)))
        - 2.0 * np.vdot(p, bilinear(q, np.linalg.solve(jac, bilinear(q, np.conj(q)))))
        + np.vdot(p, bilinear(np.conj(q), np.linalg.solve(2j * omega * np.eye(2) - jac, bilinear(q, q))))
    )
    return float(t.real / (2.0 * omega))


def euler_step_a(v, w, dt, current, a=A, b=B, eps=EPS):
    """Inline forward-Euler map for form A (simultaneous update)."""
    return v + dt * (v - v**3 / 3.0 - w + current), w + dt * eps * (v + a - b * w)


def euler_step_b(v, w, dt, current, a=A, b=B, eps=EPS):
    """Inline forward-Euler map for form B, the field F_A / eps."""
    return v + dt * (v - v**3 / 3.0 - w + current) / eps, w + dt * (v + a - b * w)


def euler_run(step, v, w, dt, current, steps, blow_up=1e6):
    """Run the inline map; return (v, w, step_index_of_blow_up_or_None, max|v|)."""
    vmax = abs(v)
    for k in range(1, steps + 1):
        v, w = step(v, w, dt, current)
        if not math.isfinite(v) or abs(v) > blow_up:
            return v, w, k, vmax
        vmax = max(vmax, abs(v))
    return v, w, None, vmax


def upward_zero_crossings(t, v, t_min):
    out = []
    for k in range(len(t) - 1):
        if t[k] > t_min and v[k] < 0.0 <= v[k + 1]:
            out.append(t[k] + (0.0 - v[k]) * (t[k + 1] - t[k]) / (v[k + 1] - v[k]))
    return out


def mean_period(crossings):
    return float(np.mean(np.diff(crossings)))


def hopf_closed_form(a, b, eps):
    """Independent closed-form Hopf currents: (I_H-, I_H+) and v_H = -/+ sqrt(1 - eps b)."""
    out = []
    for sign in (-1.0, 1.0):
        v_h = sign * math.sqrt(1.0 - eps * b)
        out.append((a / b + v_h**3 / 3.0 + (1.0 - b) * v_h / b, v_h))
    return out


@pytest.fixture(scope="module")
def reference_cycle():
    """DOP853 reference cycle at I = 0.5 from (0, 0); samples on t in (200, 400]."""

    def rhs(_t, y):
        return [y[0] - y[0] ** 3 / 3.0 - y[1] + I_CYCLE, EPS * (y[0] + A - B * y[1])]

    t_eval = np.linspace(0.0, 400.0, 40001)
    sol = solve_ivp(rhs, (0.0, 400.0), [0.0, 0.0], method="DOP853", rtol=1e-11, atol=1e-12, t_eval=t_eval)
    assert sol.success
    return sol.t, sol.y[0], sol.y[1]


def cycle_samples(reference_cycle):
    t, v, _w = reference_cycle
    mask = t > 200.0
    return t[mask], v[mask]


# ---------------------------------------------------------------------------------------
# Oracle literals
# ---------------------------------------------------------------------------------------

# Item 1 (v*, w* at the section 9 rows plus I = 1.0, 1.5), mpmath 50 digits.
EQUILIBRIA_ORACLE = {
    0.0: (-1.199408035244, -0.624260044055),
    0.1: (-1.137512228747, -0.546890285933),
    0.2: (-1.069392026599, -0.461740033248),
    0.2949: (-0.997407963053, -0.371759953816),
    0.5: (-0.804847747008, -0.131059683760),
    0.8: (-0.272900958997, 0.533873801253),
    1.0: (0.408865836943, 1.386082296179),
    1.5: (1.032480223911, 2.165600279889),
}

# Item 3: (I, T, D, type) at the section 9 rows, form A.
TD_ORACLE = [
    (0.0, -0.502579635008, 0.108069096641, "stable focus"),
    (0.1, -0.357934070548, 0.098811780515, "stable focus"),
    (0.2, -0.207599306553, 0.089190355619, "stable focus"),
    (0.2949, -0.058822644761, 0.079668649265, "stable focus"),
    (0.5, 0.288220104136, 0.057457913335, "unstable focus"),
    (0.8, 0.861525066578, 0.020766395739, "unstable node"),
    (1.0, 0.768828727381, 0.026698961448, "unstable node"),
    (1.5, -0.130015412767, 0.084224986417, "stable focus"),
]
ROUNDED_HOPF_ROW = (0.331281, -5.5055e-7)  # I, oracle T: asserted as T < 0 with |T| < 1e-6

# Item 4.
I_H_LOWER, I_H_UPPER = 0.331281337455, 1.418718662545
V_H, W_H_LOWER, W_H_UPPER = 0.96747093, -0.334338662, 2.08433866
D_H_FORM_A, D_H_FORM_B, OMEGA_H, DRE_DI = 0.075904, 11.86, 0.275506806, 0.815742774

# Item 6.
L1_UNIT, L1_SPEC_Q = 0.9719710819890, 1.0497287685
L1_ORACLE = [
    (0.8, 0.08, +0.971971081989),
    (0.8, 0.3, +0.394465609756),
    (0.5, 0.08, -0.033743656193),
    (0.4, 0.08, -0.355111845170),
    (0.3, 0.5, -0.224775357316),
    (1.2, 0.1, +2.279587734555),
]

# Item 8.
EULER_BOUND_A, EULER_BOUND_B = 4.65053979936, 0.372043183949
EULER_RHO = {0.9: 0.888620, 1.0: 1.0, 1.1: 1.121204}
EULER_BOUND_OTHER = {0.1: 3.62238256, 0.2: 2.32759815, 1.5: 1.54366796}
EULER_NO_BOUND = (0.5, 0.8, 1.0)
INV_RHO_J = 6.083860328  # 2 / rho(J) at I = 0

# Item 13.
B_DISC = 1.2
I_BOUNDARY_1, I_BOUNDARY_2 = 0.537972412170682, 0.628694254495985
SIMPLE_1, DOUBLE_1 = -0.816496580927726, 0.408248290463863


def real_pairs(equilibria):
    return [(float(v), float(w)) for v, w in equilibria]


# =======================================================================================
# Item 1 - equilibria (analytic, rigorous)
# =======================================================================================


@pytest.mark.parametrize("current", sorted(EQUILIBRIA_ORACLE))
def test_reference_item01_equilibria_numpy_roots(current):
    v_star, w_star = EQUILIBRIA_ORACLE[current]
    roots = np_equilibria(A, B, current)
    assert len(roots) == 1
    assert roots[0] == pytest.approx(v_star, abs=1e-8)
    assert (v_star + A) / B == pytest.approx(w_star, abs=1e-8)
    assert abs(v_star - v_star**3 / 3.0 - w_star + current) <= 1e-9


@pytest.mark.parametrize("current", sorted(EQUILIBRIA_ORACLE))
def test_module_item01_equilibria_match_oracle(fhn, P, current):
    v_star, w_star = EQUILIBRIA_ORACLE[current]
    eq = real_pairs(fhn.equilibria(P, current))
    assert len(eq) == 1
    v, w = eq[0]
    assert v == pytest.approx(v_star, abs=1e-8)
    assert w == pytest.approx(w_star, abs=1e-8)
    assert abs(v - v**3 / 3.0 - w + current) <= 1e-12  # residual |phi(v*)| (phi in w-eliminated form)
    assert v == pytest.approx(np_equilibria(A, B, current)[0], abs=1e-12)


def test_module_item01_equilibrium_at_default_current(fhn, P):
    (v, w), = real_pairs(fhn.equilibria(P, I_CYCLE))
    assert v == pytest.approx(-0.804847747, abs=1e-9)
    assert w == pytest.approx(-0.131059684, abs=1e-9)


# =======================================================================================
# Item 2 - three-equilibrium branch (analytic, rigorous)
# =======================================================================================

THREE_ROOTS = (-0.707106781187, 0.0, 0.707106781187)


def test_reference_item02_three_roots_numpy():
    roots = np_equilibria(A, B_DISC, A / B_DISC)
    assert roots == pytest.approx(THREE_ROOTS, abs=1e-12)
    d_vals = [np_trace_det(v, b=B_DISC)[1] for v in roots]
    assert d_vals == pytest.approx([0.032, -0.016, 0.032], abs=1e-12)


def test_module_item02_three_equilibria(fhn):
    p = fhn.FHNParams(a=A, b=B_DISC, epsilon=EPS)
    eq = real_pairs(fhn.equilibria(p, A / B_DISC))
    assert [v for v, _ in eq] == pytest.approx(THREE_ROOTS, abs=1e-12)
    assert [v for v, _ in eq] == pytest.approx(np_equilibria(A, B_DISC, A / B_DISC), abs=1e-12)
    types = []
    for v, _w in eq:
        t, d = fhn.trace_det(p, v)
        types.append((fhn.classify(t, d), d))
    assert types[1][0] == "saddle"
    assert types[1][1] == pytest.approx(-0.016, abs=1e-12)
    assert types[0][1] == pytest.approx(0.032, abs=1e-12)
    assert types[2][1] == pytest.approx(0.032, abs=1e-12)


@pytest.mark.parametrize("offset", [-1e-9, -1e-12, 0.0, 1e-12, 1e-9])
def test_module_item02_near_zero_discriminant_is_consistent(fhn, offset):
    """Near Delta = 0 the root count is consistent (1 to 3), sorted, duplicate-free; no exception."""
    p = fhn.FHNParams(a=A, b=B_DISC, epsilon=EPS)
    current = I_BOUNDARY_1 + offset
    eq = real_pairs(fhn.equilibria(p, current))
    vs = [v for v, _ in eq]
    assert 1 <= len(vs) <= 3
    assert vs == sorted(vs)
    assert all(b - a > 1e-12 for a, b in zip(vs, vs[1:]))
    for v, w in eq:
        assert w == pytest.approx((v + A) / B_DISC, abs=1e-12)
        assert abs(-v**3 / 3.0 + (1.0 - 1.0 / B_DISC) * v + (current - A / B_DISC)) <= 1e-9


# =======================================================================================
# Item 3 - T, D and type at the section 9 rows (analytic, rigorous)
# =======================================================================================


@pytest.mark.parametrize("current,t_oracle,d_oracle,kind", TD_ORACLE)
def test_reference_item03_trace_det_numpy(current, t_oracle, d_oracle, kind):
    v = np_equilibria(A, B, current)[0]
    t, d = np_trace_det(v)
    assert t == pytest.approx(t_oracle, abs=1e-8)
    assert d == pytest.approx(d_oracle, abs=1e-8)
    ev = np.linalg.eigvals(np_jacobian(v))
    assert (max(ev.real) > 0) == kind.startswith("unstable")
    assert (np.max(abs(ev.imag)) > 1e-12) == kind.endswith("focus")


def test_reference_item03_rounded_hopf_row():
    current, t_oracle = ROUNDED_HOPF_ROW
    t, _d = np_trace_det(np_equilibria(A, B, current)[0])
    assert t < 0
    assert abs(t) < 1e-6
    assert t == pytest.approx(t_oracle, abs=1e-9)


@pytest.mark.parametrize("current,t_oracle,d_oracle,kind", TD_ORACLE)
def test_module_item03_trace_det_and_type(fhn, P, current, t_oracle, d_oracle, kind):
    (v, _w), = real_pairs(fhn.equilibria(P, current))
    t, d = fhn.trace_det(P, v)
    assert t == pytest.approx(t_oracle, abs=1e-8)
    assert d == pytest.approx(d_oracle, abs=1e-8)
    assert fhn.classify(t, d) == kind


def test_module_item03_rounded_hopf_row_is_stable_not_zero(fhn, P):
    """I = 0.331281 is the rounded Hopf current: T < 0 and |T| < 1e-6, not T = 0."""
    (v, _w), = real_pairs(fhn.equilibria(P, ROUNDED_HOPF_ROW[0]))
    t, d = fhn.trace_det(P, v)
    assert t < 0
    assert abs(t) < 1e-6
    assert fhn.classify(t, d) == "stable focus"


def test_module_item03_spot_values(fhn, P):
    (v0, _), = real_pairs(fhn.equilibria(P, 0.0))
    t0, d0 = fhn.trace_det(P, v0)
    assert (t0, d0) == pytest.approx((-0.502579635, 0.108069097), abs=1e-8)
    (v5, _), = real_pairs(fhn.equilibria(P, 0.5))
    t5, d5 = fhn.trace_det(P, v5)
    assert (t5, d5) == pytest.approx((0.288220104, 0.0574579133), abs=1e-8)


# =======================================================================================
# Item 4 - Hopf pair (analytic, rigorous)
# =======================================================================================


def test_reference_item04_hopf_closed_form():
    (i_lo, v_lo), (i_hi, v_hi) = hopf_closed_form(A, B, EPS)
    assert (i_lo, i_hi) == pytest.approx((I_H_LOWER, I_H_UPPER), abs=1e-10)
    assert (v_lo, v_hi) == pytest.approx((-V_H, V_H), abs=1e-8)
    assert (v_lo + A) / B == pytest.approx(W_H_LOWER, abs=1e-8)
    assert (v_hi + A) / B == pytest.approx(W_H_UPPER, abs=1e-8)
    assert i_lo + i_hi == pytest.approx(2.0 * A / B, abs=1e-12)
    t, d = np_trace_det(v_lo)
    assert abs(t) < 1e-14
    assert d == pytest.approx(D_H_FORM_A, abs=1e-12)
    assert math.sqrt(d) == pytest.approx(OMEGA_H, abs=1e-9)
    assert d / EPS**2 == pytest.approx(D_H_FORM_B, abs=1e-9)
    # d Re(lambda)/dI = -v dv/dI with dv/dI = 1 / (v^2 - 1 + 1/b) from phi(v*(I)) = 0.
    assert -v_lo / (v_lo**2 - 1.0 + 1.0 / B) == pytest.approx(DRE_DI, abs=1e-8)
    assert -v_hi / (v_hi**2 - 1.0 + 1.0 / B) == pytest.approx(-DRE_DI, abs=1e-8)
    # Transversality closed form |v_H| b / (1 - eps b^2).
    assert V_H * B / (1.0 - EPS * B**2) == pytest.approx(DRE_DI, abs=1e-8)


def test_module_item04_hopf_pair(fhn, P):
    lower, upper = fhn.hopf_points(P)
    assert (lower.I, upper.I) == pytest.approx((I_H_LOWER, I_H_UPPER), abs=1e-10)
    assert (lower.v, upper.v) == pytest.approx((-V_H, V_H), abs=1e-8)
    assert lower.w == pytest.approx(W_H_LOWER, abs=1e-8)
    assert upper.w == pytest.approx(W_H_UPPER, abs=1e-8)
    assert lower.I + upper.I == pytest.approx(2.0 * A / B, abs=1e-12)
    assert lower.omega == pytest.approx(OMEGA_H, abs=1e-9)
    assert upper.omega == pytest.approx(OMEGA_H, abs=1e-9)
    assert lower.d_re_lambda_dI == pytest.approx(+DRE_DI, abs=1e-8)
    assert upper.d_re_lambda_dI == pytest.approx(-DRE_DI, abs=1e-8)
    assert lower.in_supported_range and upper.in_supported_range


def test_module_item04_hopf_discriminant_form_a_and_b(fhn, P):
    lower, _upper = fhn.hopf_points(P)
    t_a, d_a = fhn.trace_det(P, lower.v, form="A")
    t_b, d_b = fhn.trace_det(P, lower.v, form="B")
    assert abs(t_a) < 1e-12
    assert d_a == pytest.approx(D_H_FORM_A, abs=1e-12)
    assert d_b == pytest.approx(D_H_FORM_B, abs=1e-9)
    assert abs(t_b) < 1e-10
    # Equilibria do not depend on the form: same I_H, same fixed point.
    (v, _w), = real_pairs(fhn.equilibria(P, lower.I))
    assert v == pytest.approx(lower.v, abs=1e-8)


def test_module_item04_default_hopf_constant(fhn, P):
    assert tuple(fhn.HOPF_DEFAULT) == tuple(fhn.hopf_points(P))


# =======================================================================================
# Item 5 - independent Hopf reference (analytic, rigorous)
# =======================================================================================


def _brentq_hopf(lo, hi):
    def trace_at(current):
        v = np_equilibria(A, B, current)[0]
        return np_trace_det(v)[0]

    return brentq(trace_at, lo, hi, xtol=1e-15, rtol=1e-15)


def test_reference_item05_brentq_hopf_currents():
    assert _brentq_hopf(0.2, 0.5) == pytest.approx(I_H_LOWER, abs=1e-10)
    assert _brentq_hopf(1.2, 1.6) == pytest.approx(I_H_UPPER, abs=1e-10)
    for centre, lower_sign in ((I_H_LOWER, -1), (I_H_UPPER, +1)):
        for delta, expect in ((-1e-3, lower_sign), (+1e-3, -lower_sign)):
            v = np_equilibria(A, B, centre + delta)[0]
            ev = np.linalg.eigvals(np_jacobian(v))
            assert abs(ev[0].imag) > 0.2 and ev[0].real * ev[1].real > 0
            assert np.sign(ev[0].real) == expect


def test_module_item05_hopf_agrees_with_brentq_and_changes_sign(fhn, P):
    lower, upper = fhn.hopf_points(P)
    assert lower.I == pytest.approx(_brentq_hopf(0.2, 0.5), abs=1e-10)
    assert upper.I == pytest.approx(_brentq_hopf(1.2, 1.6), abs=1e-10)
    for point, lower_sign in ((lower, -1), (upper, +1)):
        for delta, expect in ((-1e-3, lower_sign), (+1e-3, -lower_sign)):
            (v, _w), = real_pairs(fhn.equilibria(P, point.I + delta))
            eigs = list(fhn.eigenvalues(P, v))
            assert len(eigs) == 2
            assert eigs[0].imag != 0.0 and eigs[1].imag != 0.0  # complex pair
            assert np.sign(eigs[0].real) == expect and np.sign(eigs[1].real) == expect


# =======================================================================================
# Item 6 - first Lyapunov coefficient (analytic, rigorous)
# =======================================================================================


@pytest.mark.parametrize("b,eps,expected", L1_ORACLE)
def test_reference_item06_generic_kuznetsov_matches_oracle(b, eps, expected):
    assert l1_generic(A, b, eps) == pytest.approx(expected, abs=1e-10)


def test_reference_item06_default_closed_form_literals():
    omega = math.sqrt(EPS * (1.0 - EPS * B**2))
    closed = EPS * (2.0 * B - 1.0 - EPS * B**2) / (2.0 * omega**3)
    alpha = EPS * B
    assert closed == pytest.approx(L1_SPEC_Q, abs=1e-9)
    assert closed / (1.0 + alpha**2 + omega**2) == pytest.approx(L1_UNIT, abs=1e-10)
    assert l1_generic(A, B, EPS) == pytest.approx(L1_UNIT, abs=1e-10)


def test_module_item06_l1_default_normalisations(fhn, P):
    assert fhn.first_lyapunov(P, normalisation="unit") == pytest.approx(L1_UNIT, abs=1e-10)
    assert fhn.first_lyapunov(P, normalisation="spec_q") == pytest.approx(L1_SPEC_Q, abs=1e-9)
    lower, upper = fhn.hopf_points(P)
    assert lower.l1_unit == pytest.approx(L1_UNIT, abs=1e-10)
    assert upper.l1_unit == pytest.approx(L1_UNIT, abs=1e-10)
    assert lower.criticality == "subcritical" and upper.criticality == "subcritical"


@pytest.mark.parametrize("b,eps,expected", L1_ORACLE)
def test_module_item06_l1_matches_generic_kuznetsov(fhn, b, eps, expected):
    p = fhn.FHNParams(a=A, b=b, epsilon=eps)
    value = fhn.first_lyapunov(p, normalisation="unit")
    assert value == pytest.approx(l1_generic(A, b, eps), abs=1e-12)
    assert value == pytest.approx(expected, abs=1e-10)
    assert math.copysign(1.0, value) == math.copysign(1.0, 2.0 * b - 1.0 - eps * b * b)
    lower, upper = fhn.hopf_points(p)
    expected_kind = "subcritical" if expected > 0 else "supercritical"
    assert lower.criticality == expected_kind and upper.criticality == expected_kind


# =======================================================================================
# Item 7 - no-Hopf, degenerate and out-of-range cases (analytic, rigorous)
# =======================================================================================


def test_reference_item07_conditions_and_out_of_range_current():
    assert 2.0 * BAUTIN_B - 1.0 - EPS * BAUTIN_B**2 == pytest.approx(0.0, abs=1e-14)
    # eps*b >= 1: no real v_H.  eps*b^2 >= 1 with eps*b < 1: D <= 0 at T = 0.
    v_h2 = 1.0 - 0.3 * 2.0
    assert v_h2 > 0 and 0.3 * 2.0**2 >= 1.0
    assert np_trace_det(math.sqrt(v_h2), eps=0.3, b=2.0)[1] < 0
    (i_lo, _), (i_hi, _) = hopf_closed_form(A, 0.3, EPS)
    assert i_hi == pytest.approx(4.959902244, abs=1e-8)
    assert i_lo == pytest.approx(-0.2932355772, abs=1e-8)
    assert i_hi > 2.0 and -1.0 <= i_lo <= 2.0


@pytest.mark.parametrize("b,eps", [(1.0, 1.0), (0.8, 1.3), (1.0, 2.5)])
def test_module_item07_no_hopf_when_eps_b_not_below_one(fhn, b, eps):
    assert fhn.hopf_points(fhn.FHNParams(a=A, b=b, epsilon=eps)) is None


@pytest.mark.parametrize("b,eps", [(2.0, 0.25), (2.0, 0.3), (3.0, 0.2)])
def test_module_item07_no_hopf_when_eps_b_squared_not_below_one(fhn, b, eps):
    assert eps * b < 1.0 <= eps * b * b
    assert fhn.hopf_points(fhn.FHNParams(a=A, b=b, epsilon=eps)) is None


def test_module_item07_bautin_point_is_a_candidate_only(fhn):
    p = fhn.FHNParams(a=A, b=BAUTIN_B, epsilon=EPS)
    points = fhn.hopf_points(p)
    assert points is not None
    for point in points:
        assert point.status == CANDIDATE_STATUS
        assert point.criticality is None
        assert abs(point.l1_unit) <= 1e-12


def test_module_item07_default_points_are_nondegenerate(fhn, P):
    for point in fhn.hopf_points(P):
        assert point.status == NONDEGENERATE_STATUS
        assert point.criticality in ("subcritical", "supercritical")


def test_module_item07_supported_range_flag(fhn):
    p = fhn.FHNParams(a=A, b=0.3, epsilon=EPS)
    lower, upper = fhn.hopf_points(p)
    assert upper.I == pytest.approx(4.959902244, abs=1e-8)
    assert upper.in_supported_range is False
    assert lower.I == pytest.approx(-0.2932355772, abs=1e-8)
    assert lower.in_supported_range is True


# =======================================================================================
# Item 8 - rigorous linear Euler bound at the rest point (analytic, rigorous)
# =======================================================================================


def _rest_eigs(form):
    v = np_equilibria(A, B, I_REST)[0]
    return np.linalg.eigvals(np_jacobian(v, form=form)), v


def test_reference_item08_linear_euler_bound_numpy():
    eigs_a, v = _rest_eigs("A")
    eigs_b, _ = _rest_eigs("B")
    bound_a = np_euler_bound(list(eigs_a))
    bound_b = np_euler_bound(list(eigs_b))
    assert bound_a == pytest.approx(EULER_BOUND_A, abs=1e-9)
    assert bound_b == pytest.approx(EULER_BOUND_B, abs=1e-10)
    assert bound_b == pytest.approx(EPS * bound_a, abs=1e-12)
    jac = np_jacobian(v)
    for mult, rho in EULER_RHO.items():
        m = np.eye(2) + mult * bound_a * jac
        assert max(abs(np.linalg.eigvals(m))) == pytest.approx(rho, abs=1e-6 if mult != 1.0 else 1e-9)
    inv_rho = 2.0 / max(abs(eigs_a))
    assert inv_rho == pytest.approx(INV_RHO_J, abs=1e-8)
    assert inv_rho - bound_a > 1.0  # 2/rho(J) is not an Euler bound
    for current, expected in EULER_BOUND_OTHER.items():
        v_i = np_equilibria(A, B, current)[0]
        assert np_euler_bound(list(np.linalg.eigvals(np_jacobian(v_i)))) == pytest.approx(expected, abs=1e-7)
    for current in EULER_NO_BOUND:
        v_i = np_equilibria(A, B, current)[0]
        assert np_euler_bound(list(np.linalg.eigvals(np_jacobian(v_i)))) is None


def test_module_item08_rest_point_bound_form_a_and_b(fhn, P):
    (v, _w), = real_pairs(fhn.equilibria(P, I_REST))
    bound_a = fhn.euler_linear_bound(fhn.eigenvalues(P, v, form="A"))
    bound_b = fhn.euler_linear_bound(fhn.eigenvalues(P, v, form="B"))
    assert bound_a == pytest.approx(EULER_BOUND_A, abs=1e-9)
    assert bound_b == pytest.approx(EULER_BOUND_B, abs=1e-10)
    assert bound_b == pytest.approx(EPS * bound_a, abs=1e-12)
    assert fhn.EULER_REST_BOUND_I0_FORM_A == pytest.approx(EULER_BOUND_A, abs=1e-9)
    assert fhn.EULER_REST_BOUND_I0_FORM_B == pytest.approx(EULER_BOUND_B, abs=1e-10)


def test_module_item08_euler_map_spectral_radius_and_strict_stability(fhn, P):
    (v, _w), = real_pairs(fhn.equilibria(P, I_REST))
    jac = fhn.jacobian(P, v)
    bound = fhn.euler_linear_bound(fhn.eigenvalues(P, v))
    for mult, rho in EULER_RHO.items():
        tol = 1e-9 if mult == 1.0 else 1e-6
        assert fhn.euler_map_spectral_radius(jac, mult * bound) == pytest.approx(rho, abs=tol)
    assert fhn.euler_linear_stable(jac, 0.9 * bound) is True
    assert fhn.euler_linear_stable(jac, 1.0 * bound) is False  # marginal: rho = 1, not claimed stable
    assert fhn.euler_linear_stable(jac, 1.1 * bound) is False


def test_module_item08_two_over_rho_is_not_the_bound(fhn, P):
    (v, _w), = real_pairs(fhn.equilibria(P, I_REST))
    eigs = list(fhn.eigenvalues(P, v))
    inv_rho = 2.0 / max(abs(z) for z in eigs)
    assert inv_rho == pytest.approx(INV_RHO_J, abs=1e-8)
    assert inv_rho - fhn.euler_linear_bound(eigs) > 1.0


@pytest.mark.parametrize("current", sorted(EULER_BOUND_OTHER))
def test_module_item08_bound_at_other_stable_currents(fhn, P, current):
    (v, _w), = real_pairs(fhn.equilibria(P, current))
    assert fhn.euler_linear_bound(fhn.eigenvalues(P, v)) == pytest.approx(EULER_BOUND_OTHER[current], abs=1e-7)


@pytest.mark.parametrize("current", EULER_NO_BOUND)
def test_module_item08_no_bound_when_re_lambda_not_negative(fhn, P, current):
    (v, _w), = real_pairs(fhn.equilibria(P, current))
    assert fhn.euler_linear_bound(fhn.eigenvalues(P, v)) is None


# =======================================================================================
# Item 9 - FINITE-HORIZON EMPIRICAL: forward Euler near the rest point (not a proof)
# =======================================================================================


def _empirical_rest_run(bound_a, mult, form="A"):
    v0, w0 = np_equilibria(A, B, I_REST)[0], None
    w0 = (v0 + A) / B
    dt_a = mult * bound_a
    if form == "A":
        step, dt = euler_step_a, dt_a
    else:
        step, dt = euler_step_b, EPS * dt_a
    v, w, blown, _vmax = euler_run(step, v0 + 0.01, w0, dt, I_REST, 10_000)
    return (v0, w0), (v, w), blown


@pytest.mark.parametrize("form", ["A", "B"])
def test_reference_item09_empirical_euler_near_rest_point(form):
    """Empirical (start v*+0.01, 10^4 steps): bounded and converged at 0.9x, blown up at 1.1x."""
    (v0, w0), (v, w), blown = _empirical_rest_run(EULER_BOUND_A, 0.9, form)
    assert blown is None
    assert math.hypot(v - v0, w - w0) <= 1e-8
    _eq, (v_big, _w_big), blown_big = _empirical_rest_run(EULER_BOUND_A, 1.1, form)
    assert blown_big is not None and blown_big <= 10_000
    assert abs(v_big) > 1e6


def test_reference_item09_form_a_and_form_b_maps_coincide_empirically():
    """Empirical: A and B maps at I = 0.5, dt_A = 0.05 (dt_B = eps dt_A), 10^4 steps from (0, 0)."""
    va = vb = wa = wb = 0.0
    worst = 0.0
    for _ in range(10_000):
        va, wa = euler_step_a(va, wa, 0.05, I_CYCLE)
        vb, wb = euler_step_b(vb, wb, EPS * 0.05, I_CYCLE)
        worst = max(worst, abs(va - vb))
    assert worst <= 1e-10


def test_module_item09_empirical_euler_driven_by_module_bound(fhn, P):
    """Empirical: the module's rest bound drives the same finite-horizon outcomes."""
    (v, _w), = real_pairs(fhn.equilibria(P, I_REST))
    bound = fhn.euler_linear_bound(fhn.eigenvalues(P, v))
    for form in ("A", "B"):
        (v0, w0), (vf, wf), blown = _empirical_rest_run(bound, 0.9, form)
        assert blown is None and math.hypot(vf - v0, wf - w0) <= 1e-8
        _eq, (v_big, _), blown_big = _empirical_rest_run(bound, 1.1, form)
        assert blown_big is not None and abs(v_big) > 1e6


# =======================================================================================
# Item 10 - FINITE-HORIZON EMPIRICAL: cycle stiffness heuristic (heuristic value only)
# =======================================================================================


def _cycle_rho_a(v_samples):
    rho = []
    for v in v_samples:
        t, d = np_trace_det(float(v))
        rho.append(max(abs(np.roots([1.0, -t, d]))))
    return np.array(rho)


def test_reference_item10_cycle_heuristic_values(reference_cycle):
    """Heuristic scale only (not a stability guarantee, not a divergence edge)."""
    _t, v = cycle_samples(reference_cycle)
    assert float(np.max(np.diff(_t))) <= 1e-2 + 1e-12
    rho = _cycle_rho_a(v)
    assert 2.0 / rho.max() == pytest.approx(0.7008, abs=0.002)
    vmax = float(np.max(np.abs(v)))
    assert 2.0 * EPS / (vmax**2 - 1.0) == pytest.approx(0.0555, abs=0.002)  # form B heuristic
    assert 2.0 / (rho.max() / EPS) == pytest.approx(0.0561, abs=0.002)
    frac = float(np.mean([max(np.linalg.eigvals(np_jacobian(float(x))).real) > 0 for x in v]))
    assert frac > 0.1  # observed 0.229


def test_reference_item10_empirical_euler_above_heuristic_stays_bounded(reference_cycle):
    """Empirical, labelled: Euler at 1.1x 2/rho_max from (0, 0) stays bounded; no divergence assertion."""
    _t, v = cycle_samples(reference_cycle)
    dt = 1.1 * 2.0 / _cycle_rho_a(v).max()
    _v, _w, blown, vmax = euler_run(euler_step_a, 0.0, 0.0, dt, I_CYCLE, 10_000)
    assert blown is None
    assert vmax < 3.0


def test_module_item10_cycle_stiffness_heuristic(fhn, P, reference_cycle):
    """Heuristic value only; the module docstring carries the heuristic warning."""
    _t, v = cycle_samples(reference_cycle)
    samples = [float(x) for x in v]
    assert fhn.cycle_stiffness_heuristic(samples, P, form="A") == pytest.approx(0.7008, abs=0.002)
    assert fhn.cycle_stiffness_heuristic(samples, P, form="B") == pytest.approx(0.0561, abs=0.002)
    fraction = np.mean([max(z.real for z in fhn.eigenvalues(P, x)) > 0 for x in samples])
    assert fraction > 0.1  # empirical: observed 0.229
    assert "heuristic" in (fhn.cycle_stiffness_heuristic.__doc__ or "").lower()


# =======================================================================================
# Item 11 - FINITE-HORIZON EMPIRICAL: Euler accuracy at dt = 0.01 (separate from item 10)
# =======================================================================================


def test_reference_item11_empirical_euler_period_matches_dop853(reference_cycle):
    """Empirical (I = 0.5, from (0, 0), t_end = 400, dt = 0.01): Euler period vs DOP853 to +-0.05."""
    t, v, _w = reference_cycle
    reference_period = mean_period(upward_zero_crossings(t, v, 200.0))
    assert reference_period == pytest.approx(39.4744, abs=0.01)
    steps = round(400.0 / EULER_DT_CAP)
    vv, ww = 0.0, 0.0
    times, vs = [0.0], [0.0]
    for k in range(1, steps + 1):
        vv, ww = euler_step_a(vv, ww, EULER_DT_CAP, I_CYCLE)
        times.append(k * EULER_DT_CAP)
        vs.append(vv)
    euler_period = mean_period(upward_zero_crossings(times, vs, 200.0))
    assert euler_period == pytest.approx(reference_period, abs=0.05)  # observed 39.482 vs 39.4744


def test_module_item11_euler_accuracy_cap_constant(fhn):
    assert fhn.EULER_DT_CAP == EULER_DT_CAP


# =======================================================================================
# Item 12 - classification table (rigorous; describes the linearised spectrum only)
# =======================================================================================

SADDLE = "saddle"
DOUBLE_ZERO = "non-hyperbolic: double zero eigenvalue"
ZERO_EIG = "non-hyperbolic: zero eigenvalue"
IMAGINARY = "non-hyperbolic: purely imaginary pair"

CLASSIFY_CASES = [
    # D < -tol: saddle for any T, including T = 0.
    (0.5, -0.1, SADDLE),
    (0.0, -0.1, SADDLE),
    (-0.5, -0.1, SADDLE),
    (0.0, -2e-12, SADDLE),
    # |D| <= tol, |T| <= tol: double zero eigenvalue.
    (0.0, 0.0, DOUBLE_ZERO),
    (1e-13, 1e-13, DOUBLE_ZERO),
    (-1e-13, -1e-13, DOUBLE_ZERO),
    # |D| <= tol, |T| > tol: zero eigenvalue.
    (0.5, 0.0, ZERO_EIG),
    (-0.5, 0.0, ZERO_EIG),
    (0.5, 1e-13, ZERO_EIG),
    (0.5, -1e-12, ZERO_EIG),  # exactly -tol is still zero, not a saddle
    (2e-12, 0.0, ZERO_EIG),  # |T| just above tol
    # D > tol, |T| <= tol: purely imaginary pair (a linear centre only).
    (0.0, 0.1, IMAGINARY),
    (1e-13, 0.1, IMAGINARY),
    (-1e-12, 0.1, IMAGINARY),
    (0.0, 2e-12, IMAGINARY),  # D just above tol
    # D > tol, T < -tol.
    (-0.5, 0.01, "stable node"),
    (-0.2, 0.01, "stable node"),  # T^2 = 4D exactly
    (-0.2, 0.01 + 2.5e-14, "stable node"),  # T^2 - 4D = -1e-13, within tol of the boundary
    (-0.2, 0.01 + 2.5e-12, "stable focus"),  # T^2 - 4D = -1e-11, beyond tol
    (-0.1, 0.1, "stable focus"),
    # D > tol, T > tol.
    (0.5, 0.01, "unstable node"),
    (0.2, 0.01, "unstable node"),  # T^2 = 4D exactly
    (0.2, 0.01 + 2.5e-14, "unstable node"),
    (0.2, 0.01 + 2.5e-12, "unstable focus"),
    (0.1, 0.1, "unstable focus"),
]


@pytest.mark.parametrize("t,d,expected", CLASSIFY_CASES)
def test_module_item12_classify_table(fhn, t, d, expected):
    assert fhn.classify(t, d) == expected


def test_module_item12_unstable_node_is_never_a_focus(fhn):
    assert fhn.classify(0.5, 0.01) == "unstable node"
    assert "focus" not in fhn.classify(0.5, 0.01)


def test_module_item12_centre_is_linear_only(fhn):
    label = fhn.classify(0.0, 0.1)
    assert label == IMAGINARY
    assert "centre" not in label.lower() and "center" not in label.lower()


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_module_item12_classify_rejects_non_finite(fhn, bad):
    with pytest.raises(ValueError):
        fhn.classify(bad, 0.1)
    with pytest.raises(ValueError):
        fhn.classify(0.1, bad)


# =======================================================================================
# Item 13 - discriminant branches and boundary cases (rigorous)
# =======================================================================================


def test_reference_item13_discriminant_values_and_roots():
    b = B_DISC
    assert discriminant(A, b, A / b) == pytest.approx(0.5, abs=1e-12)
    assert discriminant(A, b, 0.0) == pytest.approx(-82.1875, abs=1e-9)
    assert np_equilibria(A, b, 0.0) == pytest.approx([-1.34283695322], abs=1e-10)
    for current, simple, double in (
        (I_BOUNDARY_1, SIMPLE_1, DOUBLE_1),
        (I_BOUNDARY_2, -SIMPLE_1, -DOUBLE_1),
    ):
        assert abs(discriminant(A, b, current)) < 1e-12
        phi_double = np_trace_det(double, b=b)[1]
        assert abs(phi_double) < 1e-9  # D = 0 at the double root
        roots = np_equilibria(A, b, current)
        for expected in (simple, double):
            assert min(abs(r - expected) for r in roots) < 1e-6
    # Both sides of the first boundary: Delta ~ -/+ 2.2e-5.
    assert discriminant(A, b, I_BOUNDARY_1 - 1e-6) == pytest.approx(-2.2e-5, abs=2e-7)
    assert discriminant(A, b, I_BOUNDARY_1 + 1e-6) == pytest.approx(2.2e-5, abs=2e-7)
    assert len(np_equilibria(A, b, I_BOUNDARY_1 - 1e-6)) == 1
    assert len(np_equilibria(A, b, I_BOUNDARY_1 + 1e-6)) == 3


def test_reference_item13_p_zero_values():
    v = np_equilibria(A, 1.0, 0.5)[0]
    assert v == pytest.approx(-0.843432665301749, abs=1e-12)
    assert np_trace_det(v, b=1.0)[1] == pytest.approx(0.05691029287, abs=1e-10)
    # I = a: p = q = 0, so v^3 = 0 has the triple root 0.
    assert (3.0 * (1.0 - 1.0) / 1.0, 3.0 * (A - 1.0 * A) / 1.0) == (0.0, 0.0)
    assert np_trace_det(0.0, b=1.0)[1] == 0.0


def test_module_item13_delta_positive_three_roots(fhn):
    p = fhn.FHNParams(a=A, b=B_DISC, epsilon=EPS)
    assert len(fhn.equilibria(p, A / B_DISC)) == 3


def test_module_item13_delta_negative_single_root(fhn):
    p = fhn.FHNParams(a=A, b=B_DISC, epsilon=EPS)
    eq = real_pairs(fhn.equilibria(p, 0.0))
    assert len(eq) == 1
    assert eq[0][0] == pytest.approx(-1.34283695322, abs=1e-10)


@pytest.mark.parametrize(
    "current,simple,double",
    [(I_BOUNDARY_1, SIMPLE_1, DOUBLE_1), (I_BOUNDARY_2, -SIMPLE_1, -DOUBLE_1)],
    ids=["boundary", "mirror_boundary"],
)
def test_module_item13_repeated_root_boundary(fhn, current, simple, double):
    p = fhn.FHNParams(a=A, b=B_DISC, epsilon=EPS)
    eq = real_pairs(fhn.equilibria(p, current))
    assert len(eq) == 2  # the double root is returned once
    assert sorted(v for v, _ in eq) == pytest.approx(sorted([simple, double]), abs=1e-7)
    (v_double, _w) = min(eq, key=lambda e: abs(e[0] - double))
    t, d = fhn.trace_det(p, v_double)
    assert abs(d) <= 1e-9
    assert fhn.classify(t, d) == ZERO_EIG  # saddle-node point


@pytest.mark.parametrize(
    "current,count",
    [
        (I_BOUNDARY_1 - 1e-6, 1),
        (I_BOUNDARY_1 + 1e-6, 3),
        (I_BOUNDARY_2 - 1e-6, 3),
        (I_BOUNDARY_2 + 1e-6, 1),
    ],
)
def test_module_item13_both_sides_of_the_boundary(fhn, current, count):
    p = fhn.FHNParams(a=A, b=B_DISC, epsilon=EPS)
    roots = [v for v, _ in real_pairs(fhn.equilibria(p, current))]
    assert len(roots) == count
    expected = np_equilibria(A, B_DISC, current)
    assert roots == pytest.approx(expected, abs=1e-10)


def test_module_item13_p_zero_branch(fhn):
    p = fhn.FHNParams(a=A, b=1.0, epsilon=EPS)
    (v, w), = real_pairs(fhn.equilibria(p, 0.5))
    assert v == pytest.approx(-0.843432665301749, abs=1e-12)
    assert w == pytest.approx(v + A, abs=1e-12)
    assert fhn.trace_det(p, v)[1] == pytest.approx(0.05691029287, abs=1e-10)


def test_module_item13_p_zero_triple_root(fhn):
    p = fhn.FHNParams(a=A, b=1.0, epsilon=EPS)
    eq = real_pairs(fhn.equilibria(p, A))
    assert len(eq) == 1  # triple root returned once
    v, _w = eq[0]
    assert v == pytest.approx(0.0, abs=1e-12)
    t, d = fhn.trace_det(p, v)
    assert abs(d) <= 1e-12
    assert fhn.classify(t, d) == ZERO_EIG


# =======================================================================================
# Item 14 - validation (rigorous); the analytic module does not enforce spec section 4 ranges
# =======================================================================================


@pytest.mark.parametrize("eps", [0.0, -0.1, math.nan, math.inf])
def test_module_item14_params_reject_bad_epsilon(fhn, eps):
    with pytest.raises(ValueError):
        fhn.FHNParams(a=A, b=B, epsilon=eps)


@pytest.mark.parametrize("b", [0.0, -1.0, math.nan, math.inf])
def test_module_item14_params_reject_bad_b(fhn, b):
    with pytest.raises(ValueError):
        fhn.FHNParams(a=A, b=b, epsilon=EPS)


@pytest.mark.parametrize("a", [math.nan, math.inf, -math.inf])
def test_module_item14_params_reject_bad_a(fhn, a):
    with pytest.raises(ValueError):
        fhn.FHNParams(a=a, b=B, epsilon=EPS)


def test_module_item14_default_params_come_from_params_py(fhn):
    d = fhn.FHNParams.DEFAULT
    assert (d.a, d.b, d.epsilon) == (A, B, EPS)


@pytest.mark.parametrize("current", [math.nan, math.inf, -math.inf])
def test_module_item14_non_finite_current_rejected(fhn, P, current):
    with pytest.raises(ValueError):
        fhn.equilibria(P, current)


@pytest.mark.parametrize("v", [math.nan, math.inf])
def test_module_item14_non_finite_v_rejected(fhn, P, v):
    for func in (fhn.jacobian, fhn.trace_det, fhn.eigenvalues):
        with pytest.raises(ValueError):
            func(P, v)


@pytest.mark.parametrize("form", ["C", "a", "", None])
def test_module_item14_bad_form_rejected(fhn, P, form):
    for func in (fhn.jacobian, fhn.trace_det, fhn.eigenvalues):
        with pytest.raises(ValueError):
            func(P, 0.1, form=form)
    with pytest.raises(ValueError):
        fhn.cycle_stiffness_heuristic([0.1, 0.2], P, form=form)


@pytest.mark.parametrize("dt", [0.0, -1.0, math.nan, math.inf])
def test_module_item14_bad_dt_rejected(fhn, dt):
    jac = [[-1.0, 1.0], [0.0, -1.0]]
    with pytest.raises(ValueError):
        fhn.euler_map_spectral_radius(jac, dt)
    with pytest.raises(ValueError):
        fhn.euler_linear_stable(jac, dt)


def test_module_item14_empty_and_non_finite_eigenvalue_input_rejected(fhn):
    with pytest.raises(ValueError):
        fhn.euler_linear_bound([])
    for bad in (complex(math.nan, 0.0), complex(-1.0, math.inf), complex(math.inf, 0.0)):
        with pytest.raises(ValueError):
            fhn.euler_linear_bound([complex(-1.0, 0.0), bad])


def test_module_item14_empty_and_non_finite_v_samples_rejected(fhn, P):
    with pytest.raises(ValueError):
        fhn.cycle_stiffness_heuristic([], P)
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError):
            fhn.cycle_stiffness_heuristic([0.1, bad], P)


@pytest.mark.parametrize("current", [-3.0, -1.5, 2.5, 10.0])
def test_module_item14_current_outside_supported_range_is_accepted(fhn, P, current):
    """The 422 range check belongs to the API layer; analytic helpers only flag the range."""
    eq = real_pairs(fhn.equilibria(P, current))
    assert len(eq) == 1
    assert eq[0][0] == pytest.approx(np_equilibria(A, B, current)[0], abs=1e-10)


# =======================================================================================
# Item 15 - marginal and defective Euler map (rigorous)
# =======================================================================================

DEFECTIVE_J = [[-1.0, 1.0], [0.0, -1.0]]


def test_reference_item15_defective_map_numpy():
    m = np.eye(2) + 2.0 * np.array(DEFECTIVE_J)
    assert max(abs(np.linalg.eigvals(m))) == pytest.approx(1.0, abs=1e-6)
    assert np.linalg.norm(np.linalg.matrix_power(m, 1000), 2) == pytest.approx(2000.0, abs=1e-2)
    m_strict = np.eye(2) + 1.8 * np.array(DEFECTIVE_J)
    assert max(abs(np.linalg.eigvals(m_strict))) == pytest.approx(0.8, abs=1e-12)


def test_module_item15_defective_marginal_map(fhn):
    assert fhn.euler_linear_bound([complex(-1.0, 0.0), complex(-1.0, 0.0)]) == pytest.approx(2.0, abs=1e-12)
    assert fhn.euler_map_spectral_radius(DEFECTIVE_J, 2.0) == pytest.approx(1.0, abs=1e-12)
    assert fhn.euler_linear_stable(DEFECTIVE_J, 2.0) is False
    m = np.eye(2) + 2.0 * np.array(DEFECTIVE_J)
    assert np.linalg.norm(np.linalg.matrix_power(m, 1000), 2) > 1900.0  # oracle 2000.0
    assert fhn.euler_linear_stable(DEFECTIVE_J, 1.8) is True


# =======================================================================================
# Extra contract checks (additive; they do not change any oracle literal or tolerance)
# =======================================================================================


@pytest.mark.parametrize("bad", ["0.1", None, True])
def test_module_item14_non_numeric_input_rejected(fhn, P, bad):
    with pytest.raises(ValueError):
        fhn.equilibria(P, bad)


def test_module_item14_first_lyapunov_input_validation(fhn, P):
    with pytest.raises(ValueError):
        fhn.first_lyapunov(P, normalisation="other")
    with pytest.raises(ValueError):
        fhn.first_lyapunov(fhn.FHNParams(a=A, b=2.0, epsilon=0.25))  # eps b^2 = 1: omega not real


@pytest.mark.parametrize("bad", [[[1.0, 2.0]], 3.0, [[1.0, math.nan], [0.0, 1.0]]])
def test_module_item14_malformed_jacobian_rejected(fhn, bad):
    with pytest.raises(ValueError):
        fhn.euler_map_spectral_radius(bad, 0.1)
