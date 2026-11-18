"""Pure analytic FitzHugh-Nagumo (FHN) quantities (NL-02, math spec NL-FHN-1.2).

Standard library only. Defaults come from ``params.FITZHUGH_NAGUMO_MODERN``; derived
constants are computed at import, never copied as literals. There is no solver here.

Forms
-----
* Form A (spec 3.1, canonical): ``v' = v - v^3/3 - w + I``, ``w' = eps (v + a - b w)``.
* Form B: the rescaled field ``F_B = F_A / eps`` (not spec 3.2, which equals form A).
  ``J_B = J_A / eps``: trace and eigenvalues scale by ``1/eps``, the determinant by
  ``1/eps^2``. Equilibria, Hopf currents and the Euler map are unchanged with
  ``dt_A = dt_B / eps``.

Everything about stability here is *local and linear*. Linearised labels never decide
nonlinear stability, and ``2/rho`` style cycle scales are heuristics only.
"""

import cmath
import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from neuronlab.models.params import FITZHUGH_NAGUMO_MODERN

#: Spec section 4 supported current range; enforced by the API (422), only flagged here.
SUPPORTED_I_RANGE = (-1.0, 2.0)
#: Spec section 8.1 accuracy cap for forward Euler (form A step); the one policy literal.
EULER_DT_CAP = 0.01

_DISC_RTOL = 1e-12  # tol_Delta of the discriminant convention
_PQ_ZERO = 1e-15
_L1_TOL = 1e-12

STATUS_NONDEGENERATE = "nondegenerate Hopf"
STATUS_CANDIDATE = "Hopf candidate (l1 = 0, higher-order analysis required)"


def _finite(*values):
    for x in values:
        if isinstance(x, bool) or not isinstance(x, (int, float, complex)):
            raise ValueError(f"expected a finite number, got {x!r}")
        if isinstance(x, complex):
            ok = math.isfinite(x.real) and math.isfinite(x.imag)
        else:
            ok = math.isfinite(x)
        if not ok:
            raise ValueError(f"expected a finite number, got {x!r}")


def _check_form(form):
    if form not in ("A", "B"):
        raise ValueError(f"form must be 'A' or 'B', got {form!r}")


def _check_dt(dt):
    _finite(dt)
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt!r}")


@dataclass(frozen=True)
class FHNParams:
    """FHN parameters ``(a, b, epsilon)``.

    Spec section 4 *ranges* (``I`` in [-1, 2], ``epsilon`` in (0, 0.5]) belong to the API
    layer; this analytic module only requires ``epsilon > 0``, ``b > 0`` and finite values.
    """

    a: float
    b: float
    epsilon: float

    DEFAULT = None  # replaced below by the params.py preset

    def __post_init__(self):
        _finite(self.a, self.b, self.epsilon)
        if self.epsilon <= 0:
            raise ValueError("epsilon must be > 0")
        if self.b <= 0:
            raise ValueError("b must be > 0")


FHNParams.DEFAULT = FHNParams(
    a=FITZHUGH_NAGUMO_MODERN["a"],
    b=FITZHUGH_NAGUMO_MODERN["b"],
    epsilon=FITZHUGH_NAGUMO_MODERN["epsilon"],
)


# --- equilibria -------------------------------------------------------------------------


def equilibria(params: FHNParams, I: float) -> list:
    """All real equilibria ``(v, w)``, sorted by ``v``, no duplicates.

    Eliminating ``w = (v + a)/b`` gives ``v^3 + p v + q = 0`` with ``p = 3(1 - b)/b`` and
    ``q = 3(a - b I)/b`` (spec 5.2). Discriminant convention: ``Delta = -4 p^3 - 27 q^2``;
    ``Delta > 0`` means three distinct real roots, ``Delta < 0`` one real root. ``Delta`` is
    treated as zero when ``|Delta| <= 1e-12 * max(|4 p^3|, |27 q^2|)`` (a repeated root:
    simple root ``3q/p``, double root ``-3q/(2p)``), or when both ``p`` and ``q`` are below
    ``1e-15`` (triple root 0). A repeated root is returned once and has ``D = 0``.
    Any finite ``I`` is accepted; the supported range is the API's concern.
    """
    _finite(I)
    a, b = params.a, params.b
    p = 3.0 * (1.0 - b) / b
    q = 3.0 * (a - b * I) / b
    disc = -4.0 * p**3 - 27.0 * q**2
    if abs(p) < _PQ_ZERO and abs(q) < _PQ_ZERO:
        roots = [0.0]
    elif p != 0.0 and abs(disc) <= _DISC_RTOL * max(abs(4.0 * p**3), abs(27.0 * q**2)):
        roots = sorted({3.0 * q / p, -3.0 * q / (2.0 * p)})
    elif p == 0.0:
        roots = [math.copysign(abs(q) ** (1.0 / 3.0), -q)]
    elif p < 0.0:
        m = 2.0 * math.sqrt(-p / 3.0)
        arg = 3.0 * q / (p * m)
        if disc > 0.0:  # three real roots (trigonometric form)
            theta = math.acos(max(-1.0, min(1.0, arg))) / 3.0
            roots = sorted(m * math.cos(theta - 2.0 * math.pi * k / 3.0) for k in range(3))
        else:  # one real root (hyperbolic cosine form)
            roots = [-math.copysign(1.0, q) * m * math.cosh(math.acosh(abs(arg)) / 3.0)]
    else:  # p > 0: one real root (hyperbolic sine form)
        m = 2.0 * math.sqrt(p / 3.0)
        roots = [-m * math.sinh(math.asinh(3.0 * q / (p * m)) / 3.0)]
    return [(v, (v + a) / b) for v in roots]


# --- Jacobian, trace/determinant, eigenvalues, classification ----------------------------


def jacobian(params: FHNParams, v: float, form: str = "A") -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Jacobian at an equilibrium with first coordinate ``v`` (form B is ``J_A / eps``)."""
    _finite(v)
    _check_form(form)
    e, b = params.epsilon, params.b
    j = ((1.0 - v * v, -1.0), (e, -e * b))
    if form == "B":
        j = tuple(tuple(x / e for x in row) for row in j)
    return j


def trace_det(params: FHNParams, v: float, form: str = "A") -> Tuple[float, float]:
    """``(T, D)``: form A ``T = 1 - v^2 - eps b``, ``D = eps (1 - b + b v^2)``."""
    j = jacobian(params, v, form)
    return j[0][0] + j[1][1], j[0][0] * j[1][1] - j[0][1] * j[1][0]


def _eigs_from_td(t, d):
    s = cmath.sqrt(t * t - 4.0 * d)
    return (t + s) / 2.0, (t - s) / 2.0


def eigenvalues(params: FHNParams, v: float, form: str = "A") -> Tuple[complex, complex]:
    """The two (complex) eigenvalues of the Jacobian."""
    t, d = trace_det(params, v, form)
    return _eigs_from_td(t, d)


def classify(T: float, D: float, tol: float = 1e-12) -> str:
    """Label the *linearised spectrum only* (``|x| <= tol`` counts as zero).

    Non-hyperbolic labels mean nonlinear stability is indeterminate from the
    linearisation; a purely imaginary pair is a linear centre, never a nonlinear one.
    """
    _finite(T, D, tol)
    if D < -tol:
        return "saddle"
    if abs(D) <= tol:
        if abs(T) <= tol:
            return "non-hyperbolic: double zero eigenvalue"
        return "non-hyperbolic: zero eigenvalue"
    if abs(T) <= tol:
        return "non-hyperbolic: purely imaginary pair"
    kind = "node" if T * T - 4.0 * D >= -tol else "focus"
    return ("stable " if T < 0 else "unstable ") + kind


# --- Hopf points and first Lyapunov coefficient ------------------------------------------


@dataclass(frozen=True)
class HopfPoint:
    v: float
    w: float
    I: float
    omega: float
    d_re_lambda_dI: float
    l1_unit: float
    status: str
    criticality: Optional[str]
    in_supported_range: bool


def first_lyapunov(params: FHNParams, normalisation: str = "unit") -> float:
    """First Lyapunov coefficient ``eps (2b - 1 - eps b^2) / (2 omega^3)`` (spec q = (1, alpha - i omega)).

    ``normalisation="spec_q"`` returns this closed form; ``"unit"`` divides by
    ``|q|^2 = 1 + alpha^2 + omega^2`` (``alpha = eps b``), i.e. normalises ``|q| = 1``.
    Requires ``eps b^2 < 1`` so that ``omega`` is real.
    """
    if normalisation not in ("unit", "spec_q"):
        raise ValueError(f"unknown normalisation {normalisation!r}")
    e, b = params.epsilon, params.b
    if e * b * b >= 1.0:
        raise ValueError("first Lyapunov coefficient needs eps * b^2 < 1")
    omega = math.sqrt(e * (1.0 - e * b * b))
    closed = e * (2.0 * b - 1.0 - e * b * b) / (2.0 * omega**3)
    if normalisation == "spec_q":
        return closed
    alpha = e * b
    return closed / (1.0 + alpha * alpha + omega * omega)


def hopf_points(params: FHNParams) -> Optional[Tuple[HopfPoint, HopfPoint]]:
    """``(lower, upper)`` Hopf points, or ``None`` when there is no Hopf point.

    ``None`` when ``eps b >= 1`` (no real ``v_H``) or ``eps b^2 >= 1`` (``D <= 0`` at
    ``T = 0``: neutral saddle / Bogdanov-Takens). Transversality is
    ``|d Re(lambda)/dI| = |v_H| b / (1 - eps b^2)``, which is positive whenever the two
    conditions above fail (``v_H != 0`` since ``eps b < 1``). A point with ``l1 = 0`` is only a
    *Hopf candidate* (higher-order analysis required) and has no criticality. A current
    outside ``[-1, 2]`` is returned but flagged ``in_supported_range = False``.
    """
    a, b, e = params.a, params.b, params.epsilon
    if e * b >= 1.0 or e * b * b >= 1.0:
        return None
    v_abs = math.sqrt(1.0 - e * b)
    omega = math.sqrt(e * (1.0 - e * b * b))
    l1 = first_lyapunov(params, "unit")
    nondegenerate = abs(l1) > _L1_TOL
    criticality = None
    if nondegenerate:
        criticality = "subcritical" if l1 > 0 else "supercritical"
    points = []
    for v in (-v_abs, v_abs):
        current = a / b + v**3 / 3.0 + (1.0 - b) * v / b
        d_re = -v / (v * v - 1.0 + 1.0 / b)  # -v dv/dI
        points.append(
            HopfPoint(
                v=v,
                w=(v + a) / b,
                I=current,
                omega=omega,
                d_re_lambda_dI=d_re,
                l1_unit=l1,
                status=STATUS_NONDEGENERATE if nondegenerate else STATUS_CANDIDATE,
                criticality=criticality,
                in_supported_range=SUPPORTED_I_RANGE[0] <= current <= SUPPORTED_I_RANGE[1],
            )
        )
    return points[0], points[1]


# --- forward-Euler linear analysis -------------------------------------------------------


def euler_linear_bound(eigs: Sequence[complex]) -> Optional[float]:
    """``dt* = min(-2 Re(l) / |l|^2)`` when every ``Re(l) < 0``, else ``None``.

    The Euler map ``I + dt J`` is asymptotically stable iff ``0 < dt < dt*``. At ``dt = dt*``
    the spectral radius is 1 (marginal). ``2/rho(J)`` is *not* a general bound.
    """
    eigs = list(eigs)
    if not eigs:
        raise ValueError("empty eigenvalue sequence")
    _finite(*eigs)
    zs = [complex(z) for z in eigs]
    if any(z.real >= 0.0 for z in zs):
        return None
    return min(-2.0 * z.real / abs(z) ** 2 for z in zs)


def _matrix_2x2(j):
    try:
        (a, b), (c, d) = j
    except (TypeError, ValueError):
        raise ValueError("expected a 2x2 matrix") from None
    _finite(a, b, c, d)
    return a, b, c, d


def euler_map_spectral_radius(J, dt: float) -> float:
    """Spectral radius of ``I + dt J`` for a 2x2 ``J`` (nested sequences or arrays)."""
    _check_dt(dt)
    a, b, c, d = _matrix_2x2(J)
    m11, m12, m21, m22 = 1.0 + dt * a, dt * b, dt * c, 1.0 + dt * d
    t, det = m11 + m22, m11 * m22 - m12 * m21
    return max(abs(z) for z in _eigs_from_td(t, det))


def euler_linear_stable(J, dt: float, tol: float = 1e-12) -> bool:
    """``True`` only when ``rho(I + dt J) < 1 - tol`` (asymptotically stable).

    ``rho = 1`` is marginal and returns ``False``: for a defective matrix (a Jordan block,
    e.g. repeated real ``lambda`` with ``T^2 = 4D``) ``||M^n||`` grows without bound.
    """
    return bool(euler_map_spectral_radius(J, dt) < 1.0 - tol)


def cycle_stiffness_heuristic(v_samples: Sequence[float], params: FHNParams, form: str = "A") -> float:
    """``2 / max rho(J(v))`` along sampled cycle values: a step-size *scale* only.

    HEURISTIC. Not a stability guarantee and not a divergence edge; frozen-Jacobian
    eigenvalues do not establish nonlinear orbit stability.
    """
    _check_form(form)
    samples = list(v_samples)
    if not samples:
        raise ValueError("empty v_samples")
    _finite(*samples)
    rho = max(max(abs(z) for z in eigenvalues(params, v, form)) for v in samples)
    return 2.0 / rho


# --- derived constants (computed at import) ----------------------------------------------

HOPF_DEFAULT = hopf_points(FHNParams.DEFAULT)
_v_rest = equilibria(FHNParams.DEFAULT, 0.0)[0][0]
EULER_REST_BOUND_I0_FORM_A = euler_linear_bound(eigenvalues(FHNParams.DEFAULT, _v_rest, "A"))
EULER_REST_BOUND_I0_FORM_B = euler_linear_bound(eigenvalues(FHNParams.DEFAULT, _v_rest, "B"))
del _v_rest
