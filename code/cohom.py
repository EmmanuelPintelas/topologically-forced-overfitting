"""Core algorithms for cohomological obstructions to circle-valued Lipschitz interpolation.

Conventions
-----------
* Labels theta_i live in S^1 = R / 2piZ with the arc-length (geodesic) metric.
* wrap(a) returns the representative of a in (-pi, pi].
* Delta[i, j] = wrap(theta_j - theta_i) is the "short-way" difference along the edge i -> j.
* For a closed walk C, the label winding number is W(C) = (1/2pi) * sum_{e in C} Delta_e  (an integer).
"""
from __future__ import annotations

import itertools
import math

import numpy as np

TWO_PI = 2.0 * math.pi


# ----------------------------------------------------------------------------------------------
# basic helpers
# ----------------------------------------------------------------------------------------------
def wrap(a):
    """Representative of a in (-pi, pi]."""
    a = np.asarray(a, dtype=float)
    r = np.mod(a + math.pi, TWO_PI) - math.pi  # in [-pi, pi)
    return np.where(r == -math.pi, math.pi, r)


def pairwise_dist(X):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    G = X @ X.T
    sq = np.diag(G)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2 * G, 0.0)
    D = np.sqrt(D2)
    np.fill_diagonal(D, 0.0)
    return D


def wrapped_diffs(theta):
    """Antisymmetric matrix of short-way differences Delta_ij = wrap(theta_j - theta_i).

    Ties (difference exactly pi) are broken antisymmetrically (Delta_ij = pi for i<j)."""
    th = np.asarray(theta, dtype=float)
    A = th[None, :] - th[:, None]
    Dl = wrap(A)
    # enforce exact antisymmetry
    iu = np.triu_indices(len(th), 1)
    Dl[(iu[1], iu[0])] = -Dl[iu]
    np.fill_diagonal(Dl, 0.0)
    return Dl


def lip_pair_real(z, D):
    """McShane pairwise constant max_{i != j} |z_i - z_j| / d_ij for real values z."""
    z = np.asarray(z, dtype=float)
    n = len(z)
    if n < 2:
        return 0.0
    num = np.abs(z[:, None] - z[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.where(D > 0, num / np.where(D > 0, D, 1.0), 0.0)
    return float(R.max())


def lip_pair_circle(theta, D):
    """Pairwise lower bound max |Delta_ij| / d_ij (circle metric)."""
    Dl = np.abs(wrapped_diffs(theta))
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.where(D > 0, Dl / np.where(D > 0, D, 1.0), 0.0)
    return float(R.max())


# ----------------------------------------------------------------------------------------------
# exact L* via integer difference constraints (Theorem: cohomological McShane formula)
# ----------------------------------------------------------------------------------------------
def _constraint_weights(L, D, a):
    """c_ij(L) = floor((L d_ij - a_ij) / 2pi), a_ij = th_j - th_i (fixed representatives)."""
    C = np.floor((L * D - a) / TWO_PI + 1e-12)
    np.fill_diagonal(C, 0.0)
    return C


def _floyd_warshall_negcycle(C):
    """Return (has_negative_cycle, dist) for arc weights C[i, j] (i -> j)."""
    Dm = C.copy()
    n = Dm.shape[0]
    for k in range(n):
        Dm = np.minimum(Dm, Dm[:, [k]] + Dm[[k], :])
    neg = bool(np.any(np.diag(Dm) < -0.5))
    return neg, Dm


def feasible(L, D, theta):
    """Is there an integer lift k with Lip_pair(theta + 2 pi k) <= L ?  Returns (ok, k)."""
    th = np.mod(np.asarray(theta, dtype=float), TWO_PI)
    a = th[None, :] - th[:, None]
    C = _constraint_weights(L, D, a)
    neg, Dm = _floyd_warshall_negcycle(C)
    if neg:
        return False, None
    # potentials: k_j - k_i <= C_ij ; k = shortest-path distances from virtual source (all 0 arcs)
    k = np.minimum(0.0, Dm.min(axis=0))
    return True, k.astype(int)


def lstar_exact(X, theta, tol=1e-10, D=None):
    """Minimal Lipschitz constant of a continuous S^1-valued interpolant on a convex domain.

    Returns (Lstar, k) where k is an optimal integer lift (theta + 2 pi k is McShane-extendable
    with constant Lstar)."""
    if D is None:
        D = pairwise_dist(X)
    th = np.mod(np.asarray(theta, dtype=float), TWO_PI)
    n = len(th)
    if n < 2:
        return 0.0, np.zeros(n, dtype=int)
    lo = lip_pair_circle(th, D)  # always a lower bound
    # upper bound: lift with all k = 0
    hi = lip_pair_real(th, D) + 1e-9
    ok, k = feasible(lo, D, th)
    if ok:
        return lip_pair_real(th + TWO_PI * k, D), k
    k_best = np.zeros(n, dtype=int)
    while hi - lo > tol * max(1.0, hi):
        mid = 0.5 * (lo + hi)
        ok, k = feasible(mid, D, th)
        if ok:
            hi = mid
            k_best = k
        else:
            lo = mid
    ok, k = feasible(hi, D, th)
    if ok:
        k_best = k
    Lval = lip_pair_real(th + TWO_PI * k_best, D)
    return Lval, k_best


def lstar_bruteforce(X, theta, K=3):
    """Brute force min over k in {-K..K}^{n-1} (k_0 = 0) of Lip_pair(theta + 2 pi k)."""
    D = pairwise_dist(X)
    th = np.mod(np.asarray(theta, dtype=float), TWO_PI)
    n = len(th)
    best = math.inf
    best_k = None
    for ks in itertools.product(range(-K, K + 1), repeat=n - 1):
        k = np.array((0,) + ks)
        v = lip_pair_real(th + TWO_PI * k, D)
        if v < best:
            best, best_k = v, k
    return best, best_k


# ----------------------------------------------------------------------------------------------
# cycle (loop-duality) formula
# ----------------------------------------------------------------------------------------------
def cycle_threshold(cycle, D, Dl, Lmax):
    """Minimal L such that sum_{e in C} floor((L d_e - Delta_e)/2pi) >= -W(C) for the directed
    cycle C = (i_0, ..., i_{r-1}) (closed).  Found by bisection on [0, Lmax]."""
    edges = [(cycle[t], cycle[(t + 1) % len(cycle)]) for t in range(len(cycle))]
    d = np.array([D[i, j] for i, j in edges])
    de = np.array([Dl[i, j] for i, j in edges])
    W = int(round(de.sum() / TWO_PI))

    def ok(L):
        return np.floor((L * d - de) / TWO_PI + 1e-12).sum() >= -W

    if ok(0.0):
        return 0.0
    lo, hi = 0.0, Lmax
    if not ok(hi):
        return math.inf
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi


def lstar_cycle_formula(X, theta, max_len=None):
    """max over simple directed cycles of the cycle threshold (brute force, small n)."""
    D = pairwise_dist(X)
    Dl = wrapped_diffs(theta)
    n = len(theta)
    Lmax = lip_pair_real(np.mod(theta, TWO_PI), D) + 10.0
    best = 0.0
    best_c = None
    rmax = n if max_len is None else min(n, max_len)
    for r in range(2, rmax + 1):
        for comb in itertools.combinations(range(n), r):
            first = comb[0]
            for perm in itertools.permutations(comb[1:]):
                cyc = (first,) + perm
                t = cycle_threshold(cyc, D, Dl, Lmax)
                if t > best:
                    best, best_c = t, cyc
    return best, best_c


# ----------------------------------------------------------------------------------------------
# cohomological threshold L_coh via weighted union-find ("cohomological Kruskal")
# ----------------------------------------------------------------------------------------------
class WeightedUF:
    def __init__(self, n):
        self.parent = list(range(n))
        self.pot = [0.0] * n  # pot[i] = F(i) - F(parent[i])
        self.rank = [0] * n

    def find(self, i):
        path = []
        while self.parent[i] != i:
            path.append(i)
            i = self.parent[i]
        root = i
        # path compression with potential accumulation
        acc = 0.0
        for v in reversed(path):
            acc += self.pot[v]
            self.pot[v] = acc
            self.parent[v] = root
        return root

    def potential(self, i):
        r = self.find(i)
        return (0.0 if i == r else self.pot[i]), r

    def union(self, i, j, delta):
        """Impose F(j) - F(i) = delta.  Returns winding (integer) of the created cycle, or None."""
        pi_, ri = self.potential(i)
        pj, rj = self.potential(j)
        if ri == rj:
            mismatch = pi_ + delta - pj
            return int(round(mismatch / TWO_PI))
        # attach rj under ri: F(rj) - F(ri) = pi_ + delta - pj
        off = pi_ + delta - pj
        if self.rank[ri] < self.rank[rj]:
            self.parent[ri] = rj
            self.pot[ri] = -off
        else:
            self.parent[rj] = ri
            self.pot[rj] = off
            if self.rank[ri] == self.rank[rj]:
                self.rank[ri] += 1
        return None


def lcoh(X, theta, D=None, edges=None):
    """Cohomological threshold L_coh = max over twisted cycles C of min_{e in C} t_e,
    t_e = (2 pi - |Delta_e|)/d_e.  Returns (L_coh, edge achieving it)."""
    if D is None:
        D = pairwise_dist(X)
    Dl = wrapped_diffs(theta)
    n = len(theta)
    if edges is None:
        iu = np.triu_indices(n, 1)
        I, J = iu
    else:
        I, J = np.asarray(edges).T
    d = D[I, J]
    de = Dl[I, J]
    t = (TWO_PI - np.abs(de)) / np.where(d > 0, d, 1e-300)
    order = np.argsort(-t, kind="stable")
    uf = WeightedUF(n)
    for idx in order:
        w = uf.union(int(I[idx]), int(J[idx]), float(de[idx]))
        if w is not None and w != 0:
            return float(t[idx]), (int(I[idx]), int(J[idx]))
    return 0.0, None


# ----------------------------------------------------------------------------------------------
# vortices (discrete vorticity 2-cocycle) and twisted-cycle tests on graphs
# ----------------------------------------------------------------------------------------------
def vorticity(theta, tri):
    """w(i,j,k) = (Delta_ij + Delta_jk + Delta_ki) / 2pi in {-1, 0, 1}."""
    th = np.asarray(theta, dtype=float)
    tri = np.asarray(tri)
    i, j, k = tri[:, 0], tri[:, 1], tri[:, 2]
    s = wrap(th[j] - th[i]) + wrap(th[k] - th[j]) + wrap(th[i] - th[k])
    return np.rint(s / TWO_PI).astype(int)


def winding_of_cycle(theta, cyc):
    th = np.asarray(theta, dtype=float)
    s = 0.0
    for t in range(len(cyc)):
        s += float(wrap(th[cyc[(t + 1) % len(cyc)]] - th[cyc[t]]))
    return int(round(s / TWO_PI))


def graph_is_twisted(n, edges, theta):
    """True iff the label cocycle Delta is not exact on the graph (some cycle has W != 0)."""
    th = np.asarray(theta, dtype=float)
    uf = WeightedUF(n)
    for (i, j) in edges:
        w = uf.union(int(i), int(j), float(wrap(th[j] - th[i])))
        if w is not None and w != 0:
            return True
    return False


# ----------------------------------------------------------------------------------------------
# magnetic / fractional connection Laplacian
# ----------------------------------------------------------------------------------------------
def magnetic_laplacian(n, edges, theta, nu=0.5, weights=None, normalized=True):
    import scipy.sparse as sp

    th = np.asarray(theta, dtype=float)
    E = np.asarray(edges)
    I, J = E[:, 0], E[:, 1]
    w = np.ones(len(E)) if weights is None else np.asarray(weights, dtype=float)
    de = wrap(th[J] - th[I])
    # quadratic form Q(psi) = sum w |psi_j - e^{i nu Delta_ij} psi_i|^2
    # = sum w (|psi_i|^2 + |psi_j|^2 - 2 Re(conj(psi_j) e^{i nu Delta_ij} psi_i))
    vals = -w * np.exp(1j * nu * de)  # entry (j, i)
    A = sp.coo_matrix((vals, (J, I)), shape=(n, n))
    Hm = A + A.getH()
    deg = np.bincount(I, weights=w, minlength=n) + np.bincount(J, weights=w, minlength=n)
    Lm = sp.diags(deg.astype(complex)) + Hm
    if normalized:
        dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-300))
        Dh = sp.diags(dinv)
        Lm = Dh @ Lm @ Dh
    return Lm.tocsr(), deg


def magnetic_lambda1(n, edges, theta, nu=0.5, weights=None, k=1):
    """Smallest eigenvalue of the normalized magnetic Laplacian."""
    import scipy.sparse.linalg as sla

    Lm, deg = magnetic_laplacian(n, edges, theta, nu=nu, weights=weights, normalized=True)
    if n <= 600:
        ev = np.linalg.eigvalsh(Lm.toarray())
        return float(ev[0]), deg
    # shift-invert around 0 is fragile for singular matrices; use smallest algebraic via shift
    vals = sla.eigsh(Lm, k=k, sigma=-1e-3, which="LM", return_eigenvectors=False)
    return float(np.min(vals.real)), deg


def wild_edges_of_lift(F, edges, theta):
    """Edges where the lifted increment of F differs from the short-way difference."""
    th = np.asarray(theta, dtype=float)
    E = np.asarray(edges)
    I, J = E[:, 0], E[:, 1]
    u = F[J] - F[I]
    de = wrap(th[J] - th[I])
    return np.abs(u - de) > math.pi  # differ by a nonzero multiple of 2pi (robust to fp)
