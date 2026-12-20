"""Version 06: the coupled model with a diffusive ventricular fiber (the PDE model).

WHAT CHANGES FROM THE ODE MODEL (p01, p19)
-------------------------------------------
The atrium is unchanged: one modified Van der Pol oscillator with the same
time-warped rate variation (p19).

The single ventricular oscillator is replaced by a one-dimensional fiber of the
same modified Van der Pol tissue, 0 <= s <= 1. Diffusion acts on the
voltage-like variable x, written in the first-order (Lienard) form

    dx/dt = alpha_V * (w - F(x)) + D * d2x/ds2
    dw/dt = ( -g(x) + drive(s) * (x_A - x) ) / alpha_V

with F(x) = x^3/3 - (v1+v2) x^2/2 + v1 v2 x   (so F'(x) = (x - v1)(x - v2))
and  g(x) = x (x + d)(x + e) / (d e).
The atrium drives the near end of the fiber, a junction region 0 <= s <= ell
(ell = 0.1), through the same kind of coupling term as the ODE, with density
K/ell so that the TOTAL drive delivered to the fiber equals K, exactly as in
the ODE (where the single ventricle receives K). Both ends of the fiber are
insulated (no-flux boundaries).

    dw/dt = ( -g(x) + (K/ell) * chi_[0,ell](s) * (x_A - x) ) / alpha_V

A drive applied at one grid point only would deliver a total drive that shrinks
with the grid spacing (K times the width of one point), so the fiber would
almost never follow the atrium one-to-one and the result would depend on the
grid. The junction form is grid-independent and reduces to the ODE exactly.

WHY THIS FORM
-------------
For one fiber point (whose control volume is the whole fiber, so it receives the
whole drive K) and no diffusion, this is exactly the ODE ventricle:
differentiating x' = alpha (w - F(x)) gives
x'' + alpha F'(x) x' + g(x) = K (x_A - x).
Adding D d2x/ds2 to the SECOND-order equation would instead give a nonlinear
wave equation (signals travelling at a fixed speed, like sound). Adding it to
the first-order (Lienard) form gives a true reaction-diffusion equation, the
same construction by which the FitzHugh-Nagumo cable model descends from the
Van der Pol oscillator.

DISCRETIZATION (method of lines)
--------------------------------
M equally spaced points, h = 1/(M-1), centred second differences, no-flux
ends by mirror ghost points. State vector:

    [x_A, y_A, x_0, ..., x_{M-1}, w_0, ..., w_{M-1}]     (length 2 + 2M)

An analytic sparse Jacobian is supplied so that the BDF solver stays fast.
"""

import numpy as np
from scipy.sparse import csc_matrix

from p01_av_model import ModelParameters
from p19_rate_variability import RateWobble


class FiberModel:
    """Right-hand side, Jacobian and initial state of the discretized PDE model."""

    def __init__(self, alpha_v, coupling, diffusion, nodes, wobble=None,
                 parameters=None, junction=0.1):
        if nodes < 1:
            raise ValueError("nodes must be at least 1")
        p = parameters or ModelParameters()
        self.alpha_a = float(p.alpha_a)
        self.alpha_v = float(alpha_v)
        self.coupling = float(coupling)
        self.diffusion = float(diffusion)
        self.nodes = int(nodes)
        self.v1, self.v2, self.d, self.e = float(p.v1), float(p.v2), float(p.d), float(p.e)
        self.wobble = wobble or RateWobble()
        self.size = 2 + 2 * self.nodes
        self.ix = slice(2, 2 + self.nodes)            # fiber x values
        self.iw = slice(2 + self.nodes, self.size)    # fiber w values
        # Diffusion factor D/h^2 (no diffusion with a single point).
        self.lam = 0.0 if self.nodes == 1 else self.diffusion * (self.nodes - 1) ** 2
        self.junction = float(junction)
        self.drive = self._drive_coefficients()
        self._pattern()

    def _drive_coefficients(self):
        """Coupling coefficient of each point: (K/ell) x (share of its control volume inside [0, ell]).

        Point j represents the interval [(j-1/2)h, (j+1/2)h] clipped to [0, 1]. The
        coefficients integrate to K over the fiber for any number of points; with one
        point the coefficient is exactly K (the ODE).
        """
        M = self.nodes
        if M == 1:
            return np.array([self.coupling])
        h = 1.0 / (M - 1)
        centres = np.arange(M) * h
        low = np.clip(centres - h / 2, 0.0, 1.0)
        high = np.clip(centres + h / 2, 0.0, 1.0)
        overlap = np.clip(np.minimum(high, self.junction) - low, 0.0, None)
        return (self.coupling / self.junction) * overlap / (high - low)

    # --- model functions -------------------------------------------------------
    def F(self, x):
        return x ** 3 / 3.0 - 0.5 * (self.v1 + self.v2) * x ** 2 + self.v1 * self.v2 * x

    def Fp(self, x):
        return (x - self.v1) * (x - self.v2)

    def g(self, x):
        return x * (x + self.d) * (x + self.e) / (self.d * self.e)

    def gp(self, x):
        return ((x + self.d) * (x + self.e) + x * (x + self.e) + x * (x + self.d)) / (self.d * self.e)

    def laplacian(self, x):
        """Second difference with no-flux (mirror) ends, divided by h^2 and times D."""
        if self.nodes == 1:
            return np.zeros(1)
        lap = np.empty_like(x)
        lap[1:-1] = x[:-2] - 2.0 * x[1:-1] + x[2:]
        lap[0] = 2.0 * (x[1] - x[0])
        lap[-1] = 2.0 * (x[-2] - x[-1])
        return self.lam * lap

    # --- initial state -----------------------------------------------------------
    def initial_state(self, atrium=(0.1, 0.1), ventricle=(-0.1, 0.1)):
        """Same initial conditions as the ODE (p20), applied at every fiber point.

        The ODE ventricle state (x, x') is converted to the Lienard variable
        w = x'/alpha_V + F(x).
        """
        x0, v0 = ventricle
        state = np.empty(self.size)
        state[0], state[1] = atrium
        state[self.ix] = x0
        state[self.iw] = v0 / self.alpha_v + self.F(x0)
        return state

    # --- right-hand side -----------------------------------------------------------
    def rhs(self, t, s):
        xa, ya = s[0], s[1]
        x, w = s[self.ix], s[self.iw]
        r = self.wobble.rate(t)
        out = np.empty(self.size)
        out[0] = r * ya
        out[1] = r * (-self.alpha_a * self.Fp(xa) * ya - self.g(xa))
        out[self.ix] = self.alpha_v * (w - self.F(x)) + self.laplacian(x)
        dw = -self.g(x) + self.drive * (xa - x)
        out[self.iw] = dw / self.alpha_v
        return out

    # --- Jacobian ------------------------------------------------------------------
    def _pattern(self):
        """Fixed sparsity pattern; values are filled in by jacobian()."""
        M, rows, cols = self.nodes, [], []
        def add(i, j):
            rows.append(i); cols.append(j)
        add(0, 1); add(1, 0); add(1, 1)                       # atrium
        for j in range(M):
            xj, wj = 2 + j, 2 + M + j
            add(xj, xj); add(xj, wj)                           # reaction
            if M > 1:
                if j > 0:
                    add(xj, xj - 1)
                if j < M - 1:
                    add(xj, xj + 1)
            add(wj, xj)
            if self.drive[j] != 0.0:
                add(wj, 0)                                     # atrial drive into the junction
        self._rows = np.array(rows)
        self._cols = np.array(cols)

    def jacobian(self, t, s):
        M = self.nodes
        xa, ya = s[0], s[1]
        x = s[self.ix]
        r = self.wobble.rate(t)
        values = {}
        values[(0, 1)] = r
        values[(1, 0)] = r * (-self.alpha_a * (2.0 * xa - self.v1 - self.v2) * ya - self.gp(xa))
        values[(1, 1)] = -r * self.alpha_a * self.Fp(xa)
        fp = self.Fp(x)
        gp = self.gp(x)
        for j in range(M):
            xj, wj = 2 + j, 2 + M + j
            diag = -self.alpha_v * fp[j]
            if M > 1:
                if j == 0:
                    diag -= 2.0 * self.lam
                    values[(xj, xj + 1)] = 2.0 * self.lam
                elif j == M - 1:
                    diag -= 2.0 * self.lam
                    values[(xj, xj - 1)] = 2.0 * self.lam
                else:
                    diag -= 2.0 * self.lam
                    values[(xj, xj - 1)] = self.lam
                    values[(xj, xj + 1)] = self.lam
            values[(xj, xj)] = diag
            values[(xj, wj)] = self.alpha_v
            values[(wj, xj)] = (-gp[j] - self.drive[j]) / self.alpha_v
            if self.drive[j] != 0.0:
                values[(wj, 0)] = self.drive[j] / self.alpha_v
        data = np.array([values.get((i, j), 0.0) for i, j in zip(self._rows, self._cols)])
        return csc_matrix((data, (self._rows, self._cols)), shape=(self.size, self.size))

    # --- events --------------------------------------------------------------------
    def events(self):
        """Upward zero crossings: atrium, near end (s=0) and far end (s=1) of the fiber."""
        near, far = 2, 2 + self.nodes - 1

        def atrial(t, s):
            return s[0]

        def proximal(t, s):
            return s[near]

        def distal(t, s):
            return s[far]

        for f in (atrial, proximal, distal):
            f.direction = 1
            f.terminal = False
        return [atrial, proximal, distal]


def check_jacobian(model, t=3.7, seed=0):
    """Largest relative difference between the analytic and a finite-difference Jacobian."""
    rng = np.random.default_rng(seed)
    s = model.initial_state() + 0.1 * rng.standard_normal(model.size)
    J = model.jacobian(t, s).toarray()
    numeric = np.zeros_like(J)
    f0 = model.rhs(t, s)
    for k in range(model.size):
        step = 1e-7 * max(1.0, abs(s[k]))
        sp = s.copy(); sp[k] += step
        numeric[:, k] = (model.rhs(t, sp) - f0) / step
    scale = np.maximum(1.0, np.abs(numeric))
    return float(np.max(np.abs(J - numeric) / scale))


if __name__ == "__main__":
    for nodes in (1, 5, 41):
        m = FiberModel(alpha_v=8.0, coupling=0.25, diffusion=0.01, nodes=nodes)
        h = 1.0 if nodes == 1 else 1.0 / (nodes - 1)
        volume = np.ones(1) if nodes == 1 else np.r_[0.5, np.ones(nodes - 2), 0.5] * h
        print(f"nodes={nodes:3d}: state size {m.size}, Jacobian check {check_jacobian(m):.2e}, "
              f"total drive {float((m.drive * volume).sum()):.4f} (= K = 0.25), "
              f"points driven {int((m.drive > 0).sum())}")
