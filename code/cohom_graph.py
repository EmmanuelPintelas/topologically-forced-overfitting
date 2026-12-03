"""Sparse-graph versions: L*_G on a spanner via vectorized Bellman-Ford, kNN / Delaunay graphs."""
from __future__ import annotations

import math

import numpy as np

from cohom import TWO_PI, wrap

def bellman_ford_feasible(n, I, J, c, max_iter=None):
    """Difference constraints x_j - x_i <= c_e for arcs (I_e -> J_e). Returns (ok, x)."""
    x = np.zeros(n)
    it = n + 1 if max_iter is None else max_iter
    for _ in range(it):
        cand = x[I] + c
        new = x.copy()
        np.minimum.at(new, J, cand)
        if np.array_equal(new, x):
            return True, x
        x = new
    return False, None


def lstar_graph(Xd, theta, edges, tol=1e-9):
    """Exact threshold L*_G using only the constraints on graph edges (both directions).

    Xd : (n, D) coordinates;  edges : (m, 2) undirected edge list.
    Returns (L*_G, k)."""
    th = np.mod(np.asarray(theta, float), TWO_PI)
    E = np.asarray(edges)
    I = np.r_[E[:, 0], E[:, 1]]
    J = np.r_[E[:, 1], E[:, 0]]
    d = np.linalg.norm(Xd[I] - Xd[J], axis=1)
    a = th[J] - th[I]
    n = len(th)

    def feas(L):
        c = np.floor((L * d - a) / TWO_PI + 1e-12)
        return bellman_ford_feasible(n, I, J, c)

    de = np.abs(wrap(a))
    lo = float(np.max(de / d))
    ok, x = feas(lo)
    if ok:
        return lo, x.astype(int)
    hi = float(np.max(np.abs(a) / d)) + 1e-9
    xb = np.zeros(n)
    while hi - lo > tol * max(1.0, hi):
        mid = 0.5 * (lo + hi)
        ok, x = feas(mid)
        if ok:
            hi, xb = mid, x
        else:
            lo = mid
    z = th + TWO_PI * xb
    val = float(np.max(np.abs(z[J] - z[I]) / d))
    return val, xb.astype(int)


def knn_edges(X, k):
    from scipy.spatial import cKDTree

    tree = cKDTree(X)
    _, idx = tree.query(X, k=k + 1)
    n = X.shape[0]
    I = np.repeat(np.arange(n), k)
    J = idx[:, 1:].ravel()
    E = np.sort(np.c_[I, J], axis=1)
    E = np.unique(E, axis=0)
    return E


def delaunay_edges_and_tris(X):
    from scipy.spatial import Delaunay

    tri = Delaunay(X)
    T = tri.simplices
    E = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [0, 2]]])
    E = np.unique(np.sort(E, axis=1), axis=0)
    return E, T


def stretch_factor(X, edges):
    """max over pairs of d_G(i,j) / |x_i - x_j| (dense Dijkstra; small n only)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import shortest_path

    n = X.shape[0]
    E = np.asarray(edges)
    w = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
    G = sp.coo_matrix((w, (E[:, 0], E[:, 1])), shape=(n, n)).tocsr()
    SP = shortest_path(G, directed=False)
    Dm = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        R = np.where(Dm > 0, SP / Dm, 1.0)
    return float(np.nanmax(R))
