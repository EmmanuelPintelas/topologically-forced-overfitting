"""Extra experiments: (1) Monte Carlo check of the exact vortex expectation and concentration;
(2) GPU-exact L* on rotation orbits for large n (asymptotics).
The timings of Table 5 are produced by exp_timing.py."""
import json
import math
import os
import sys
import time

import numpy as np
import torch

from cohom import TWO_PI, lcoh, lip_pair_circle, lip_pair_real, magnetic_lambda1, pairwise_dist, vorticity, wrap
from cohom_graph import delaunay_edges_and_tris, knn_edges

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "..", "results", "extra")
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def vortex_mc(n=1500, draws=400, etas=(0.02, 0.05, 0.1, 0.2, 0.3, 0.5)):
    from exp_noise2d import clean_field
    rng = np.random.default_rng(123)
    X = rng.uniform(size=(n, 2))
    thc = np.mod(clean_field(X), TWO_PI)
    E, T = delaunay_edges_and_tris(X)
    wc = vorticity(thc, T)
    pair = lambda a, b: np.abs(wrap(thc[T[:, b]] - thc[T[:, a]]))
    dsum = pair(1, 2) + pair(0, 2) + pair(0, 1)
    out = []
    for eta in etas:
        Vexp = float(np.sum((1 - eta) ** 3 * (wc != 0) + eta * (1 - eta) ** 2 * dsum / TWO_PI
                            + (3 * eta**2 * (1 - eta) + eta**3) / 4))
        Vs = []
        for _ in range(draws):
            th = thc.copy()
            m = rng.uniform(size=n) < eta
            th[m] = rng.uniform(0, TWO_PI, size=m.sum())
            Vs.append(int((vorticity(th, T) != 0).sum()))
        Vs = np.array(Vs)
        rec = dict(eta=eta, n_tris=len(T), V_mean=float(Vs.mean()), V_std=float(Vs.std()), V_expected=Vexp,
                   V_asym=float(len(T) * (3 * eta**2 - 2 * eta**3) / 4),
                   mean_clean_spread=float(dsum.mean() / 3))
        out.append(rec)
        print(rec, flush=True)
    return out


def fw_feasible_gpu(L, D, a):
    C = torch.floor((L * D - a) / TWO_PI + 1e-6)
    C.fill_diagonal_(0.0)
    n = C.shape[0]
    for k in range(n):
        C = torch.minimum(C, C[:, k:k + 1] + C[k:k + 1, :])
        if k % 256 == 0 and bool((torch.diagonal(C) < -0.5).any()):
            return False, None
    if bool((torch.diagonal(C) < -0.5).any()):
        return False, None
    kk = torch.clamp(C.min(dim=0).values, max=0.0)
    return True, kk


def lstar_gpu(Xn, th, tol=1e-7):
    Xt = torch.tensor(Xn, dtype=torch.float64, device=dev)
    D = torch.cdist(Xt, Xt).float()
    tht = torch.tensor(np.mod(th, TWO_PI), dtype=torch.float32, device=dev)
    a = tht[None, :] - tht[:, None]
    Dn = D.cpu().numpy().astype(np.float64)
    lo = lip_pair_circle(th, Dn)
    hi = lip_pair_real(np.mod(th, TWO_PI), Dn) + 1e-6
    kbest = torch.zeros(len(th), device=dev)
    ok, kk = fw_feasible_gpu(lo, D, a)
    if ok:
        return lip_pair_real(np.mod(th, TWO_PI) + TWO_PI * kk.cpu().numpy(), Dn), lo
    while hi - lo > tol * max(1.0, hi):
        mid = 0.5 * (lo + hi)
        ok, kk = fw_feasible_gpu(mid, D, a)
        if ok:
            hi, kbest = mid, kk
        else:
            lo = mid
    z = np.mod(th, TWO_PI) + TWO_PI * kbest.cpu().numpy()
    return lip_pair_real(z, Dn), lo


def orbit_scaling():
    import exp_orbit as EO
    canvas = EO.get_digit(7, 0)
    res = []
    for n in [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]:
        reps = 6 if n <= 512 else (3 if n <= 2048 else 2)
        for rep in range(reps):
            rng = np.random.default_rng(1000 + rep)
            ang = np.sort(rng.uniform(0, TWO_PI, size=n))
            Xn = EO.render(canvas, ang).numpy().astype(np.float64)
            t0 = time.time()
            Ls, Llo = lstar_gpu(Xn, ang)
            t1 = time.time() - t0
            gaps = wrap(np.roll(ang, -1) - ang)
            gaps[-1] = ang[0] + TWO_PI - ang[-1]
            j = int(np.argmax(gaps))
            dcut = float(np.linalg.norm(Xn[(j + 1) % n] - Xn[j]))
            Dn = pairwise_dist(Xn) if n <= 2048 else None
            Lc = lcoh(Xn, ang, D=Dn)[0] if Dn is not None else float("nan")
            Lp = lip_pair_circle(ang, Dn) if Dn is not None else float("nan")
            rec = dict(n=n, rep=rep, Lstar=Ls, Lstar_lo=Llo, Lcoh=Lc, Lpair=Lp, gap_max=float(gaps[j]),
                       d_cut=dcut, cut_bound=(TWO_PI - gaps[j]) / dcut, t=t1)
            res.append(rec)
            print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    return res


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("mc", "all"):
        json.dump(vortex_mc(), open(os.path.join(OUT, "vortex_mc.json"), "w"), indent=1)
    if which in ("orbit", "all"):
        json.dump(orbit_scaling(), open(os.path.join(OUT, "orbit_scaling.json"), "w"), indent=1)
