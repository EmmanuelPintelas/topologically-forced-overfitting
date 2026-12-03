"""Experiment B: label noise in circular regression on [0,1]^2.

Pre-training diagnostics (vortices, eta-hat, L*_G, L_coh, magnetic lambda_1) and training dynamics of
defect nucleation: scalar heads create cuts (wild edges), vector heads create zeros (point vortices)."""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from cohom import TWO_PI, lcoh, magnetic_lambda1, vorticity, wrap
from cohom_graph import delaunay_edges_and_tris, lstar_graph

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "..", "results", "noise2d")
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clean_field(X):
    return TWO_PI * (0.5 * X[:, 0] + 0.15 * np.sin(TWO_PI * X[:, 1]))


def eta_hat_from_vortex_fraction(v):
    # solve (3 e^2 - 2 e^3)/4 = v on [0, 1]
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if (3 * mid**2 - 2 * mid**3) / 4 < v:
            lo = mid
        else:
            hi = mid
    return lo


class RFFNet(nn.Module):
    def __init__(self, dout, nfeat=256, sigma=12.0, width=512, depth=3, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("B", torch.randn(2, nfeat, generator=g) * sigma)
        layers, d = [], 2 * nfeat
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU()]
            d = width
        layers += [nn.Linear(d, dout)]
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        z = TWO_PI * x @ self.B
        return self.mlp(torch.cat([torch.cos(z), torch.sin(z)], 1))


def triangle_windings(model, X, T, m=12):
    """Winding of arg g around each triangle boundary (vector head)."""
    P = X[T]  # (nt, 3, 2)
    s = np.linspace(0, 1, m, endpoint=False)
    pts = []
    for a, b in [(0, 1), (1, 2), (2, 0)]:
        pts.append(P[:, a, None, :] * (1 - s)[None, :, None] + P[:, b, None, :] * s[None, :, None])
    pts = np.concatenate(pts, 1)  # (nt, 3m, 2)
    with torch.no_grad():
        g = model(torch.tensor(pts.reshape(-1, 2), dtype=torch.float32, device=dev)).cpu().numpy()
    a = np.arctan2(g[:, 1], g[:, 0]).reshape(len(T), -1)
    a = np.concatenate([a, a[:, :1]], 1)
    return np.rint(np.sum(wrap(np.diff(a, axis=1)), 1) / TWO_PI).astype(int)


def grid_zeros(model, res=400):
    xs = np.linspace(0, 1, res + 1)
    G = np.stack(np.meshgrid(xs, xs, indexing="ij"), -1).reshape(-1, 2)
    with torch.no_grad():
        g = model(torch.tensor(G, dtype=torch.float32, device=dev)).cpu().numpy()
    a = np.arctan2(g[:, 1], g[:, 0]).reshape(res + 1, res + 1)
    w = (wrap(a[1:, :-1] - a[:-1, :-1]) + wrap(a[1:, 1:] - a[1:, :-1])
         + wrap(a[:-1, 1:] - a[1:, 1:]) + wrap(a[:-1, :-1] - a[:-1, 1:]))
    idx = np.rint(w / TWO_PI).astype(int)
    return int((idx > 0).sum()), int((idx < 0).sum())


def run(eta, seed, head, n=1500, steps=4000, log_every=250, sigma=3.0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n, 2))
    th_clean = np.mod(clean_field(X), TWO_PI)
    noisy = rng.uniform(size=n) < eta
    th = th_clean.copy()
    th[noisy] = rng.uniform(0, TWO_PI, size=noisy.sum())
    E, T = delaunay_edges_and_tris(X)
    vort = vorticity(th, T)
    V = int((vort != 0).sum())
    diag = dict(eta=eta, seed=seed, head=head, n=n, n_edges=len(E), n_tris=len(T), n_noisy=int(noisy.sum()),
                n_vortices=V, vortex_fraction=V / len(T),
                vortex_fraction_pred=(3 * eta**2 - 2 * eta**3) / 4,
                eta_hat=eta_hat_from_vortex_fraction(V / len(T)))
    # exact conditional expectation of the vortex count (given positions + clean field)
    wc = vorticity(th_clean, T)
    pair = lambda a, b: np.abs(wrap(th_clean[T[:, b]] - th_clean[T[:, a]]))
    dsum = pair(1, 2) + pair(0, 2) + pair(0, 1)  # sum over the choice of the noisy vertex
    def expected_V(e):
        return float(np.sum((1 - e) ** 3 * (wc != 0) + e * (1 - e) ** 2 * dsum / TWO_PI
                            + (3 * e ** 2 * (1 - e) + e ** 3) / 4))
    diag["V_expected_exact"] = expected_V(eta)
    # practical estimator: replace clean spreads by the median observed edge spread
    dmed = float(np.median(np.abs(wrap(th[E[:, 1]] - th[E[:, 0]]))))
    def expected_frac_proxy(e):
        return 3 * e * (1 - e) ** 2 * dmed / TWO_PI + (3 * e ** 2 * (1 - e) + e ** 3) / 4
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if expected_frac_proxy(mid) < V / len(T):
            lo = mid
        else:
            hi = mid
    diag["eta_hat_corrected"] = lo
    diag["median_edge_spread"] = dmed
    t0 = time.time()
    LG, _ = lstar_graph(X, th, E)
    diag["Lstar_G"] = LG
    diag["t_Lstar"] = time.time() - t0
    t0 = time.time()
    Lc, _ = lcoh(X, th, edges=E)
    diag["L_coh"] = Lc
    diag["t_Lcoh"] = time.time() - t0
    t0 = time.time()
    lam, deg = magnetic_lambda1(n, E, th, nu=0.5)
    diag["lambda1"] = lam
    diag["spectral_wild_lb"] = 2 * len(E) * lam / 4
    diag["vortex_wild_lb"] = math.ceil(V / 2)
    diag["t_lambda"] = time.time() - t0
    # training
    torch.manual_seed(seed)
    model = RFFNet(1 if head == "scalar" else 2, sigma=sigma, seed=seed).to(dev)
    Xg = torch.tensor(X, dtype=torch.float32, device=dev)
    thg = torch.tensor(th, dtype=torch.float32, device=dev)
    tgt = torch.stack([torch.cos(thg), torch.sin(thg)], 1)
    Xte = rng.uniform(size=(20000, 2))
    thte = np.mod(clean_field(Xte), TWO_PI)
    Xteg = torch.tensor(Xte, dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    de = wrap(th[E[:, 1]] - th[E[:, 0]])
    log = []
    for s in range(steps + 1):
        if (s % log_every == 0) or (s <= 1000 and s % 25 == 0):
            with torch.no_grad():
                out_tr = model(Xg).cpu().numpy()
                out_te = model(Xteg).cpu().numpy()
            if head == "scalar":
                ptr, pte = out_tr[:, 0], out_te[:, 0]
            else:
                ptr = np.arctan2(out_tr[:, 1], out_tr[:, 0])
                pte = np.arctan2(out_te[:, 1], out_te[:, 0])
            tr_err = np.abs(wrap(ptr - th))
            te_err = np.abs(wrap(pte - thte))
            rec = dict(step=s, train_err=float(tr_err.mean()), train_fit_frac=float((tr_err < 0.1).mean()),
                       noisy_fit_frac=float((tr_err[noisy] < 0.1).mean()) if noisy.any() else 1.0,
                       test_err=float(te_err.mean()))
            if head == "scalar":
                u = ptr[E[:, 1]] - ptr[E[:, 0]]
                rec["n_wild"] = int((np.abs(u - de) > math.pi).sum())
                wild_e = np.abs(u - de) > math.pi
                key = {tuple(e): k for k, e in enumerate(map(tuple, E))}
                tri_e = np.array([[key[tuple(sorted((t[a], t[b])))] for a, b in ((0, 1), (1, 2), (0, 2))] for t in T])
                has_wild = wild_e[tri_e].any(1)
                rec["vortex_tris_with_wild_edge_frac"] = float(has_wild[vort != 0].mean()) if V else 1.0
            else:
                tw = triangle_windings(model, X, T)
                rec["n_pred_vortex_tris"] = int((tw != 0).sum())
                rec["n_pred_vortex_on_label_vortex"] = int(((tw != 0) & (vort != 0)).sum())
                zp, zn = grid_zeros(model)
                rec["zeros_pos"], rec["zeros_neg"] = zp, zn
            log.append(rec)
        if s == steps:
            break
        opt.zero_grad()
        out = model(Xg)
        if head == "scalar":
            loss = (1 - torch.cos(out[:, 0] - thg)).mean()
        else:
            loss = ((out - tgt) ** 2).sum(1).mean()
        loss.backward()
        opt.step()
        sched.step()
    diag["log"] = log
    if seed == 0 and eta in (0.1,):
        res = 300
        xs = np.linspace(0, 1, res)
        G = np.stack(np.meshgrid(xs, xs, indexing="ij"), -1).reshape(-1, 2)
        with torch.no_grad():
            g = model(torch.tensor(G, dtype=torch.float32, device=dev)).cpu().numpy()
        np.savez(os.path.join(OUT, f"field_{head}_eta{eta}.npz"), X=X, th=th, noisy=noisy, T=T, vort=vort,
                 G=G, g=g, res=res)
    return diag


def main():
    etas = [float(a) for a in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0.0, 0.05, 0.1, 0.2, 0.3]
    seeds = [0, 1, 2]
    allres = []
    for eta in etas:
        for head in ["scalar", "vector"]:
            for seed in seeds:
                d = run(eta, seed, head)
                allres.append(d)
                last = d["log"][-1]
                print(f"eta={eta} head={head} seed={seed} V={d['n_vortices']} eta_hat={d['eta_hat']:.3f} "
                      f"L*G={d['Lstar_G']:.1f} Lcoh={d['L_coh']:.1f} lam1={d['lambda1']:.2e} "
                      f"spec_lb={d['spectral_wild_lb']:.1f} | final {last}", flush=True)
                with open(os.path.join(OUT, "noise2d_results.json"), "w") as f:
                    json.dump(allres, f)


if __name__ == "__main__":
    main()
