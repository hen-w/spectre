# Distributed under the MIT License.
# See LICENSE.txt for details.

# Independent reference implementation of the constraint-radiation-preserving
# boundary law of the CCZ4 gradient-projection scheme, used as a test oracle.
#
# Independence from the C++ implementation:
# - the chart maps are SciPy matrix exponentials and Frechet derivatives
#   (GradientProjectionReference), the potential Jacobian a complex step;
# - the spacetime metric jet is assembled as the product P^T diag(-a^2, g) P
#   of jets with the shift matrix P;
# - the incoming projector P_in is the spectral projector of the ordered real
#   Schur decomposition of the assembled 43x43 normal matrix, and the readout
#   is L6 = B6 P_in (no closed-form elimination);
# - the physical screen is the eigen-decomposition inverse square root of the
#   screen metric of the given tangents;
# - the exterior trace is a pivoted dense solve in the orthonormal Schur basis;
# - the readout rates are the complete normal-derivative solve of the ten
#   boundary equations (rather than the eliminated formula), with the readout
#   derivative an eighth-order centered difference of the Schur readout.
#
# Arrays crossing the C++ interface are flat: Y = (w[13], q[10 * i + A]),
# stacked derivatives dY[43 * a + k] (a = t, x, y, z or the three spatial
# directions), tangents[3 * A + i], matrices row-major.

import GradientProjectionReference as ref
import numpy as np
from scipy import linalg as la

STF = ref.STF


def _tensor(v):
    return np.einsum("a,aij->ij", v, STF)


def _product(a, b):
    x, dx, ddx = a
    y, dy, ddy = b
    return (
        x @ y,
        dx @ y + x @ dy,
        ddx @ y
        + x @ ddy
        + dx[:, None] @ dy[None, :]
        + dx[None, :] @ dy[:, None],
    )


class _Point:
    def __init__(self, u, normal, tangents, f):
        self.u = np.array(u, dtype=float)
        self.normal = np.array(normal, dtype=float)
        self.tangents = np.reshape(np.array(tangents, dtype=float), (2, 3))
        self.f = f
        self.h = _tensor(self.u[:5])
        self.tilde = la.expm(2.0 * self.h)
        self.inverse_tilde = la.inv(self.tilde)
        self.normal_matrix = ref.curved_normal_impl(self.u, self.normal, f)

    def rhs(self, w, q):
        return ref.original_rhs_impl(self.u, w, np.reshape(q, (3, 10)), self.f)

    def rhs_jacobian(self, w, q):
        q = np.reshape(q, (3, 10))
        return ref.jacobian(
            lambda v: ref.original_rhs_impl(v, w, q, self.f), self.u
        )

    def jet(self, y, dy, second=True):
        """The spacetime metric jet and Z4 covector jet of the trace y with
        derivatives dy[a] (a = t, x, y, z). Without `second`, only the metric
        and its first derivatives are meaningful."""
        u = self.u
        w, q = y[:13], y[13:]
        du = np.vstack((self.rhs(w, q), np.reshape(q, (3, 10))))
        ddu = np.zeros((4, 4, 10))
        if second:
            jacobian = (
                self.rhs_jacobian(w, q) if np.any(du) else np.zeros((10, 10))
            )
            for c in range(4):
                value = jacobian @ du[c] + self.rhs(dy[c, :13], dy[c, 13:])
                ddu[c, 0] = value
                ddu[0, c] = value
            for i in range(3):
                ddu[1 + i, 1:] = np.reshape(dy[1 + i, 13:], (3, 10))
        h = self.h
        dtilde = np.array(
            [ref.tangent_matrix(h, _tensor(du[c, :5])) for c in range(4)]
        )
        ddtilde = np.zeros((4, 4, 3, 3))
        if second:
            ddtilde = np.array(
                [
                    [
                        ref.tangent_matrix(h, _tensor(ddu[c, d, :5]))
                        + ref.second_derivative_matrix(
                            h, _tensor(du[c, :5]), _tensor(du[d, :5])
                        )
                        for d in range(4)
                    ]
                    for c in range(4)
                ]
            )
        p = u[5]
        scale = p**-2
        dscale = -2.0 * du[:, 5] / p**3
        ddscale = (
            6.0 * np.outer(du[:, 5], du[:, 5]) / p**4
            - 2.0 * ddu[:, :, 5] / p**3
        )
        g = np.zeros((4, 4))
        dg = np.zeros((4, 4, 4))
        ddg = np.zeros((4, 4, 4, 4))
        g[1:, 1:] = self.tilde * scale
        dg[:, 1:, 1:] = (
            dtilde * scale + dscale[:, None, None] * self.tilde[None, :, :]
        )
        ddg[:, :, 1:, 1:] = (
            ddtilde * scale
            + ddscale[:, :, None, None] * self.tilde
            + dscale[:, None, None, None] * dtilde[None, :]
            + dscale[None, :, None, None] * dtilde[:, None]
        )
        g[0, 0] = -u[6] ** 2
        dg[:, 0, 0] = -2.0 * u[6] * du[:, 6]
        ddg[:, :, 0, 0] = -2.0 * (
            u[6] * ddu[:, :, 6] + np.outer(du[:, 6], du[:, 6])
        )
        shift_matrix = np.eye(4)
        shift_matrix[1:, 0] = u[7:]
        d_shift_matrix = np.zeros((4, 4, 4))
        d_shift_matrix[:, 1:, 0] = du[:, 7:]
        dd_shift_matrix = np.zeros((4, 4, 4, 4))
        dd_shift_matrix[:, :, 1:, 0] = ddu[:, :, 7:]
        shift_jet = (shift_matrix, d_shift_matrix, dd_shift_matrix)
        metric = _product(
            tuple(v.swapaxes(-1, -2) for v in shift_jet),
            _product((g, dg, ddg), shift_jet),
        )
        inverse = self.inverse_tilde
        dinverse = -inverse @ dtilde @ inverse
        z = np.empty(4)
        dz = np.empty((4, 4))
        z[1:] = 0.5 * (
            self.tilde @ w[7:10] - np.einsum("jk,jik->i", inverse, dtilde[1:])
        )
        z[0] = u[7:] @ z[1:] - u[6] * w[6]
        dz[:, 1:] = 0.5 * (
            dtilde @ w[7:10]
            + dy[:, 7:10] @ self.tilde.T
            - np.einsum("ajk,jik->ai", dinverse, dtilde[1:])
            - np.einsum("jk,ajik->ai", inverse, ddtilde[:, 1:])
        )
        dz[:, 0] = (
            du[:, 7:] @ z[1:]
            + dz[:, 1:] @ u[7:]
            - du[:, 6] * w[6]
            - u[6] * dy[:, 6]
        )
        return (*metric, z, dz)

    def frame(self):
        g = self.jet(np.zeros(43), np.zeros((4, 43)), second=False)[0]
        inverse = la.inv(g)
        lapse = 1.0 / np.sqrt(-inverse[0, 0])
        time = -lapse * inverse[:, 0]
        gamma = g[1:, 1:]
        side = la.solve(gamma, self.normal)
        side = side / np.sqrt(side @ gamma @ side)
        tangents = self.tangents.T
        screen_metric = tangents.T @ gamma @ tangents
        values, vectors = la.eigh(screen_metric)
        inverse_root = vectors @ np.diag(values**-0.5) @ vectors.T
        screen = tangents @ inverse_root
        return time, np.r_[0.0, side], np.vstack((np.zeros(2), screen))

    def residual(self, y, dy, chi, kappa, gauge_target=None):
        g, dg, ddg, z, dz = self.jet(y, dy)
        time, side, screen = self.frame()
        null = time + side
        lowered = (dg.swapaxes(0, 1) + dg.transpose(1, 2, 0) - dg) / 2.0
        upper = np.einsum("ab,bij->aij", la.inv(g), lowered)
        riemann = (
            ddg.transpose(2, 0, 1, 3)
            + ddg.transpose(0, 2, 3, 1)
            - ddg.transpose(2, 0, 3, 1)
            - ddg.transpose(0, 2, 1, 3)
        ) / 2.0
        riemann = (
            riemann
            + np.einsum("mad,mbc->abcd", lowered, upper)
            - np.einsum("mac,mbd->abcd", lowered, upper)
        )
        constraint = null @ (dz - np.einsum("kij,k->ij", upper, z))
        theta = -time @ z
        constraint = (
            constraint
            + chi * z
            + 0.5 * kappa * (z + (g @ time) * (theta - side @ z))
        )
        tidal = np.einsum(
            "a,bA,c,dB,abcd->AB", null, screen, null, screen, riemann
        )
        radiation = np.array(
            [tidal[0, 0] - tidal[1, 1], tidal[0, 1] + tidal[1, 0]]
        ) / np.sqrt(2.0)
        physical = np.r_[-time @ constraint, constraint[1:], -2.0 * radiation]
        if gauge_target is None:
            return physical

        # Differentiate G_mu = Gamma_{mu ab} k^a k^b from the full metric jet.
        inv = la.inv(g)
        dinv = -inv @ dg[0] @ inv
        alpha = self.u[6]
        dtime = 0.5 * alpha**2 * dinv[0, 0] * time - alpha * dinv[:, 0]
        dgamma = dg[0, 1:, 1:]
        s = side[1:]
        ds = -la.solve(g[1:, 1:], dgamma @ s) + 0.5 * (s @ dgamma @ s) * s
        dk = dtime + np.r_[0.0, ds]
        dgdot = ddg[0]
        dconnection = (
            dgdot.swapaxes(0, 1) + dgdot.transpose(1, 2, 0) - dgdot
        ) / 2.0
        gauge = np.einsum("abc,b,c->a", dconnection, null, null)
        gauge += 2 * np.einsum("abc,b,c->a", lowered, null, dk)
        return np.r_[physical, gauge - gauge_target]

    def expansion(self, y, radius):
        g, dg, _, _, _ = self.jet(y, np.zeros((4, 43)), second=False)
        time, side, _ = self.frame()
        gamma = g[1:, 1:]
        inverse_gamma = la.inv(gamma)
        screen = inverse_gamma - np.outer(side[1:], side[1:])
        lowered = (dg.transpose(1, 0, 2) + dg.transpose(1, 2, 0) - dg) * 0.5
        upper = np.einsum("ab,bij->aij", la.inv(g), lowered)
        spatial = dg[1:, 1:, 1:]
        space = 0.5 * np.einsum(
            "ab,bij->aij",
            inverse_gamma,
            spatial.transpose(1, 0, 2) + spatial.transpose(1, 2, 0) - spatial,
        )
        norm = np.sqrt(self.normal @ inverse_gamma @ self.normal)
        extrinsic = -upper[0, 1:, 1:] / time[0]
        hessian = (
            np.eye(3) - np.outer(self.normal, self.normal)
        ) / radius - np.einsum("k,kij->ij", self.normal, space)
        return 0.5 * np.sum(screen * (hessian / norm - extrinsic))

    def principal(self, d):
        dy = np.vstack((self.normal_matrix @ d, np.outer(self.normal, d)))
        return self.residual(np.zeros(43), dy, 0.0, 0.0)

    def incoming(self):
        a = self.normal_matrix
        tolerance = 43 * np.finfo(float).eps * la.norm(a, 2)
        t, q, count = la.schur(
            a, output="real", sort=lambda re, im: re > tolerance
        )
        assert count == 10, count
        right = q[:, :count]
        x = la.solve_sylvester(
            t[:count, :count], -t[count:, count:], t[:count, count:]
        )
        left = (right + q[:, count:] @ x.T).T
        return right, left

    def gauge_rows(self):
        time, side, _ = self.frame()
        null = time + side
        rows = []
        for y in np.eye(43):
            dg = self.jet(y, np.zeros((4, 43)), second=False)[1]
            lowered = (dg.swapaxes(0, 1) + dg.transpose(1, 2, 0) - dg) / 2.0
            rows.append(np.einsum("abc,b,c->a", lowered, null, null))
        return np.column_stack(rows)

    def readout_matrix(self):
        return np.vstack((self.physical_readout(), self.gauge_rows()))

    def physical_readout(self):
        right, left = self.incoming()
        return np.column_stack([self.principal(v) for v in right.T]) @ left


def _readout_derivative(u, normal, tangents, y, du, f):
    u = np.array(u, dtype=float)
    du = np.array(du, dtype=float)
    scale = np.ones(10)
    scale[5] = abs(u[5])
    scale[6] = abs(u[6])
    size = np.max(np.abs(du) / scale)
    if size == 0.0:
        return np.zeros(6)
    epsilon = 3.0e-3 / size
    weights = {
        1: 4.0 / 5.0,
        2: -1.0 / 5.0,
        3: 4.0 / 105.0,
        4: -1.0 / 280.0,
    }
    result = np.zeros(6)
    for k, weight in weights.items():
        plus = _Point(u + k * epsilon * du, normal, tangents, f)
        minus = _Point(u - k * epsilon * du, normal, tangents, f)
        result += weight * (
            plus.physical_readout() @ y - minus.physical_readout() @ y
        )
    return result / epsilon


# Flat pypp interface


def readouts(u, normal, tangents, y, f):
    return _Point(u, normal, tangents, f).readout_matrix() @ np.array(y)


def incoming_projector(u, normal, tangents, f):
    right, left = _Point(u, normal, tangents, f).incoming()
    return (right @ left).ravel()


def frame(u, normal, tangents, f):
    time, side, screen = _Point(u, normal, tangents, f).frame()
    return np.concatenate((time, side, screen[:, 0], screen[:, 1]))


def exterior_trace(u, normal, tangents, y, z, f):
    point = _Point(u, normal, tangents, f)
    right, _ = point.incoming()
    w = point.readout_matrix()
    y = np.array(y)
    return y + right @ np.linalg.solve(w @ right, np.array(z) - w @ y)


def expansion(u, normal, tangents, radius, y, f):
    return float(_Point(u, normal, tangents, f).expansion(np.array(y), radius))


def residuals(u, normal, tangents, radius, y, dy, kappa, f):
    point = _Point(u, normal, tangents, f)
    y = np.array(y)
    chi = point.expansion(y, radius)
    return point.residual(y, np.reshape(np.array(dy), (4, 43)), chi, kappa)


def readout_derivative(u, normal, tangents, y, du, f):
    return _readout_derivative(u, normal, tangents, np.array(y), du, f)


def readout_rates(
    u, normal, tangents, radius, y, tangential, provisional, fit, kappa, f
):
    """The ten readout rates from the complete normal-derivative solve."""
    point = _Point(u, normal, tangents, f)
    y = np.array(y)
    tangential = np.reshape(np.array(tangential), (3, 43))
    provisional = np.array(provisional)
    fit = np.array(fit)
    normal = point.normal
    right, left = point.incoming()
    read = np.column_stack([point.principal(v) for v in right.T]) @ left
    a = point.normal_matrix
    chi = point.expansion(y, radius)
    # Known mixed derivatives d_N q_j = d_j (N . q), zero pure normal ones.
    seed = np.zeros(43)
    q_gradient = tangential[:, 13:].reshape(3, 3, 10)
    seed[13:] = np.einsum("k,jkc->jc", normal, q_gradient).ravel()

    g = point.jet(np.zeros(43), np.zeros((4, 43)), second=False)[0]
    time, side, _ = point.frame()
    null = time + side
    u = point.u
    gamma = g[1:, 1:]
    beta, lapse = u[7:], u[6]
    d_gamma = (
        ref.tangent_matrix(point.h, _tensor(fit[:5])) / u[5] ** 2
        - 2.0 * fit[5] / u[5] * gamma
    )
    g_dot = np.zeros((4, 4))
    g_dot[1:, 1:] = d_gamma
    g_dot[0, 1:] = g_dot[1:, 0] = d_gamma @ beta + gamma @ fit[7:]
    g_dot[0, 0] = (
        -2.0 * lapse * fit[6]
        + beta @ d_gamma @ beta
        + 2.0 * beta @ gamma @ fit[7:]
    )
    gauge_target = -chi * g_dot @ null

    def equations(d):
        dy = np.vstack((a @ d + provisional, tangential + np.outer(normal, d)))
        return point.residual(y, dy, chi, kappa, gauge_target)

    base = equations(seed)
    derivative = np.column_stack([equations(seed + v) - base for v in right.T])
    d = seed + right @ np.linalg.solve(derivative, -base)
    y_dot = a @ d + provisional
    physical = read @ y_dot + _readout_derivative(
        point.u, normal, point.tangents.ravel(), y, fit, point.f
    )
    return np.r_[physical, gauge_target]
