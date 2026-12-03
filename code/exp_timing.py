"""Timing of the pre-training diagnostics on kNN graphs (L_coh, magnetic lambda_1, vortex counts)."""
import json
import math
import os
import time

import numpy as np
import scipy.sparse.linalg as sla

from cohom import TWO_PI, WeightedUF, magnetic_laplacian, vorticity, wrap
from cohom_graph import delaunay_edges_and_tris, knn_edges

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "..", "results", "extra")


def lambda1_cg(n, E, th, nu=0.5, sigma=-1e-3):
    Lm, _ = magnetic_laplacian(n, E, th, nu=nu, normalized=True)
    import scipy.sparse as sp
    Ls = (Lm - sigma * sp.identity(n, dtype=complex, format="csr")).tocsr()

    def solve(b):
        x, info = sla.cg(Ls, b, rtol=1e-10, maxiter=5000)
        return x

    OP = sla.LinearOperator((n, n), matvec=solve, dtype=complex)
    vals = sla.eigsh(Lm, k=1, sigma=sigma, OPinv=OP, which="LM", return_eigenvectors=False, tol=1e-8)
    return float(np.min(vals.real))


def lcoh_edges(X, th, E):
    d = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
    Dl = wrap(th[E[:, 1]] - th[E[:, 0]])
    t = (TWO_PI - np.abs(Dl)) / d
    order = np.argsort(-t)
    uf = WeightedUF(len(th))
    for idx in order:
        w = uf.union(int(E[idx, 0]), int(E[idx, 1]), float(Dl[idx]))
        if w is not None and w != 0:
            return float(t[idx])
    return 0.0


def main():
    rng = np.random.default_rng(5)
    out = []
    for D_in, ns in [(2, [10**3, 10**4, 10**5, 10**6]), (10, [10**3, 10**4, 10**5])]:
        for n in ns:
            X = rng.uniform(size=(n, D_in))
            th = np.mod(TWO_PI * 2 * X[:, 0] + 0.2 * rng.normal(size=n), TWO_PI)
            m = rng.uniform(size=n) < 0.1
            th[m] = rng.uniform(0, TWO_PI, size=m.sum())
            t0 = time.time(); E = knn_edges(X, 10); tk = time.time() - t0
            t0 = time.time(); Lc = lcoh_edges(X, th, E); tc = time.time() - t0
            rec = dict(D=D_in, n=n, m=int(len(E)), t_knn=tk, t_lcoh=tc, Lcoh=Lc)
            if n <= 10**5:
                t0 = time.time(); lam = lambda1_cg(n, E, th); rec["t_lambda"] = time.time() - t0
                rec["lambda1"] = lam
            out.append(rec)
            print(rec, flush=True)
    for n in [10**5, 10**6]:
        X = rng.uniform(size=(n, 2)); th = rng.uniform(0, TWO_PI, size=n)
        t0 = time.time(); E, T = delaunay_edges_and_tris(X); tdel = time.time() - t0
        t0 = time.time(); V = int((vorticity(th, T) != 0).sum()); tv = time.time() - t0
        rec = dict(D=2, n=n, n_tris=int(len(T)), t_delaunay=tdel, t_vortex=tv, V=V, frac=V / len(T))
        out.append(rec)
        print(rec, flush=True)
    json.dump(out, open(os.path.join(OUT, "timings.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
