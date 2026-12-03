"""Secondary verifications: funnels (L_coh gap), spanners, spectral bound, vortex statistics,
noise-free twisted circle asymptotics."""
import itertools
import math

import numpy as np

from cohom import (TWO_PI, lcoh, lip_pair_circle, lstar_exact, magnetic_lambda1, pairwise_dist,
                   vorticity, wrap)
from cohom_graph import delaunay_edges_and_tris, lstar_graph, stretch_factor

rng = np.random.default_rng(1)


def funnel(W, d=1.0, m=200, R=None):
    """Two endpoints at distance d joined by a long detour (circle of radius R) along which the
    labels wind W times."""
    if R is None:
        R = 3.0 * W * d
    # detour: arc of a big circle from x0=(0,0) to xm=(d,0) going around through the upper half
    c = np.array([d / 2, math.sqrt(max(R**2 - (d / 2) ** 2, 0))])
    a0 = math.atan2(0 - c[1], 0 - c[0])
    a1 = math.atan2(0 - c[1], d - c[0])
    # go the long way: from a0 decreasing to a1 - 2pi? choose the arc that does NOT contain the chord
    angs = np.linspace(a0, a1 - TWO_PI if a1 > a0 else a1, m)
    X = np.c_[c[0] + R * np.cos(angs), c[1] + R * np.sin(angs)]
    th = np.mod(np.linspace(0, TWO_PI * W, m), TWO_PI)
    return X, th


def main():
    print("== funnels: multi-winding forced through one edge ==")
    for W in [1, 2, 3, 4, 5]:
        X, th = funnel(W)
        D = pairwise_dist(X)
        Ls, _ = lstar_exact(X, th, D=D)
        Lc, _ = lcoh(X, th, D=D)
        Lp = lip_pair_circle(th, D)
        print(f"W={W}  L*={Ls:8.4f}  L_coh={Lc:8.4f}  L_pair={Lp:8.4f}  ratio={Ls/max(Lc,Lp):6.3f}"
              f"  2piW/d={TWO_PI*W:8.4f}")

    print("\n== spanner approximation (Delaunay) ==")
    worst = 0.0
    n_equal = 0
    for trial in range(20):
        n = 120
        X = rng.uniform(size=(n, 2))
        th = np.mod(3 * np.arctan2(X[:, 1] - 0.5, X[:, 0] - 0.5) + 0.3 * rng.normal(size=n), TWO_PI)
        flip = rng.uniform(size=n) < 0.05
        th[flip] = rng.uniform(0, TWO_PI, size=flip.sum())
        E, _ = delaunay_edges_and_tris(X)
        Lg, _ = lstar_graph(X, th, E)
        Ls, _ = lstar_exact(X, th)
        t = stretch_factor(X, E)
        ok = (Lg <= Ls * (1 + 1e-7)) and (Ls <= t * Lg * (1 + 1e-7))
        worst = max(worst, Ls / Lg)
        n_equal += int(abs(Ls / Lg - 1) < 1e-6)
        if not ok:
            print("VIOLATION", Lg, Ls, t)
    print(f"max L*/L*_G over trials = {worst:.4f} (Delaunay stretch <= 1.998)")
    print(f"L*_G = L* (relative tolerance 1e-6) in {n_equal}/20 trials")

    print("\n== spectral bound: min_k w(wild(k)) >= vol * lambda_1 / 4 ==")
    viol = 0
    ratios = []
    for trial in range(60):
        n = 7
        X = rng.uniform(size=(n, 2))
        th = rng.uniform(0, TWO_PI, size=n)
        E = np.array(list(itertools.combinations(range(n), 2)))
        Dm = pairwise_dist(X)
        keep = Dm[E[:, 0], E[:, 1]] < 0.6
        E = E[keep]
        if len(E) < 3:
            continue
        de = wrap(th[E[:, 1]] - th[E[:, 0]])
        best = math.inf
        for ks in itertools.product(range(-2, 3), repeat=n - 1):
            k = np.array((0,) + ks)
            z = th + TWO_PI * k
            u = z[E[:, 1]] - z[E[:, 0]]
            wild = np.abs(u - de) > math.pi
            best = min(best, wild.sum())
        lam_best = 0.0
        for nu in [0.25, 0.5, 0.75]:
            lam, deg = magnetic_lambda1(n, E, th, nu=nu)
            lam_best = max(lam_best, lam)
        vol = 2 * len(E)
        bound = vol * lam_best / 4
        if bound > best + 1e-9:
            viol += 1
        ratios.append((best, bound))
    print(f"violations: {viol} / {len(ratios)}")
    print("examples (min wild, spectral lower bound):", [(b, round(s, 3)) for b, s in ratios[:10]])

    print("\n== vortex probability under uniform label noise ==")
    for eta in [0.05, 0.1, 0.2, 0.4, 1.0]:
        N = 400000
        c = rng.uniform(0, TWO_PI, size=(N, 1)) * np.ones((1, 3))
        noisy = rng.uniform(size=(N, 3)) < eta
        lab = np.where(noisy, rng.uniform(0, TWO_PI, size=(N, 3)), c)
        tri = np.arange(3 * N).reshape(N, 3)
        w = vorticity(lab.ravel(), tri)
        emp = np.mean(w != 0)
        pred = (3 * eta**2 - 2 * eta**3) / 4
        se = math.sqrt(pred * (1 - pred) / N)
        print(f"eta={eta:4.2f}  empirical={emp:.5f}  predicted={pred:.5f}  s.e.={se:.5f}"
              f"  |emp-pred|/s.e.={abs(emp - pred) / se:.2f}")

    print("\n== noise-free twisted circle: L* = (2pi - phi_max)/(2 sin(phi_max/2)) and L* x phi_max/2pi ==")
    worst_formula = 0.0
    for n in [50, 100, 200, 400, 800]:
        vals = []
        for rep in range(5):
            ang = np.sort(rng.uniform(0, TWO_PI, size=n))
            X = np.c_[np.cos(ang), np.sin(ang)]
            th = ang.copy()
            Ls, _ = lstar_exact(X, th)
            gaps = np.diff(np.r_[ang, ang[0] + TWO_PI])
            phimax = gaps.max()  # largest circular spacing
            gmax = 2 * math.sin(phimax / 2)  # chord length of the largest gap
            formula = (TWO_PI - phimax) / gmax
            worst_formula = max(worst_formula, abs(Ls - formula) / formula)
            vals.append((Ls * phimax / TWO_PI, Ls * gmax / TWO_PI, Ls, n / math.log(n)))
        v = np.array(vals)
        print(f"n={n:4d}  mean L* x phi_max/2pi={v[:,0].mean():.4f}  mean L* x chord_max/2pi={v[:,1].mean():.4f}"
              f"  mean L*={v[:,2].mean():9.2f}  n/log n={v[0,3]:7.2f}")
    print(f"max rel |L* - (2pi - phi_max)/(2 sin(phi_max/2))| = {worst_formula:.3e}")


if __name__ == "__main__":
    main()
