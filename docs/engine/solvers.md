# ODE solvers

NeuronLab integrates initial-value problems

\[
y'(t) = f(t, y(t)), \quad y(t_0) = y_0
\]

with explicit solvers in `neuronlab.solvers`: **Euler** and **RK4** (fixed step), and **RK45** (adaptive Dormand–Prince 5(4)). All return a frozen `Result` with time-major storage: `t` has shape `(n,)` and `y` has shape `(n, m)`.

```python
from neuronlab.solvers import Euler, RK4, RK45

res = RK4().solve(f, (t0, t1), y0, dt=0.01)
```

## Fixed-step methods (Euler and RK4)

Both use the same driver (`integrate_fixed`): nominal step size `dt`, one shortened **last** step so `t[-1]` equals `t1` exactly, and optional `event_hook(t, y)` for state resets between steps (not counted in `nfev`).

### Grid rule (`n_steps`)

For span \(\Delta t = t_1 - t_0\) and nominal `dt`, let \(r = \Delta t / dt\). The number of steps is `round(r)` when \(|r - \mathrm{round}(r)| \le 10^{-9}\max(1, r)\), otherwise `ceil(r)`, with a minimum of one step. Interior steps use length `dt`; the final step uses \(h = t_1 - t_k\) so the endpoint lands on \(t_1\).

This matches the reference integrator used in `tests/test_solvers_fixed_step.py` and avoids endpoint superconvergence artifacts (for example RK4 on the harmonic oscillator measured at \(2\pi\) instead of \(t = 2\)).

### Forward Euler

One RHS evaluation per step: \(y_{k+1} = y_k + h f(t_k, y_k)\). Local truncation order 1; first-order global error on smooth problems when \(h \to 0\).

### Classical RK4

Four RHS evaluations per step with Butcher weights \(1/6, 1/3, 1/3, 1/6\). Fourth-order local truncation on smooth problems; global error typically scales as \(O(h^4)\) when the step grid resolves the interval (see `docs/figures/convergence_*.png`, produced by `scripts/plot_convergence.py`).

### `event_hook` (fixed-step only)

After each accepted step, `event_hook(t_next, y.copy())` may return `None` (keep `y`) or a finite array with the same shape as `y` to replace the state before the next step (for example a spike reset). It does not stop integration and does not add to `nfev`.

## Adaptive RK45

`RK45().solve(f, (t0, t1), y0, rtol=..., atol=..., max_steps=..., dense_output=..., events=...)` implements Dormand–Prince 5(4) with embedded error estimate and FSAL (the last stage derivative of an accepted step seeds the next).

### Error scale and step controller

Per-step error is the RMS of the embedded estimate divided by a component-wise scale \(\texttt{atol} + \texttt{rtol}\cdot\max(|y|, |y_{\mathrm{new}}|)\). A rejected step shrinks \(h\) using safety factor `0.9`, exponent \(1/5\), and clamp factors `0.2` … `10`. Accepted steps may increase \(h\) under the same rule. Integration stops with `status == 1` if `max_steps` is exhausted, \(h\) underflows, or the state becomes non-finite.

`atol` must be \(> 0\) when a component starts at zero with a non-zero derivative; otherwise purely relative scaling is undefined and the run fails (`status == 1`).

### Dense output

With `dense_output=True`, `Result.sol(t)` evaluates a fourth-order interpolant on each accepted step (Hairer–Norsett–Wanner polynomial in normalized time). Queries outside \([t_0, t_{\mathrm{end}}]\) raise `ValueError`. Dense evaluation does not add to `nfev`.

### Event location

`events` may be a callable `g(t, y) -> float` or a sequence of such functions. On each **accepted** step, crossings are detected from the sign of `g` at step ends; when `g_lo * g_hi < 0`, the zero is located by bisection on the dense interpolant. Optional `g.direction` in `{-1, 0, +1}` filters falling, either, or rising crossings. Events are **non-terminal** (integration continues to `t1`) and do not reset state. Event function calls are not included in `nfev`. Rejected steps never emit events.

## Convergence figures

Regenerate log–log global error plots (exponential decay and harmonic oscillator at \(t = 2\)):

```bash
uv run python scripts/plot_convergence.py
```

Output: `docs/figures/convergence_expdecay.png`, `docs/figures/convergence_harmonic.png`.