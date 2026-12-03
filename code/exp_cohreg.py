"""Experiment D: cohomological regularisation on a twisted target.

Data: points on the unit circle with a non-uniform (von Mises) density, label = angle (degree one).
Every continuous S^1-valued interpolant must cut somewhere (Theorem 3.6); a uniform gradient penalty fights
this unavoidable cut, whereas the cohomological penalty is switched off on the optimal twist transversal
S* (wild edges of the optimal lift k* of Theorem 3.3) and enforces smoothness everywhere else."""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn

from cohom import TWO_PI, lstar_exact, pairwise_dist, wrap

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "..", "results", "cohreg")
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sample_angles(rng, n, kappa=1.5, mu=0.0):
    a = rng.vonmises(mu, kappa, size=n)
    return np.mod(a, TWO_PI)


class Net(nn.Module):
    def __init__(self, width=256, depth=3):
        super().__init__()
        layers, d = [], 2
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        layers += [nn.Linear(d, 1)]
        self.f = nn.Sequential(*layers)

    def forward(self, x):
        return self.f(x)[:, 0]


def polygon_points(X, order, edges_keep, m=8):
    s = torch.linspace(0, 1, m + 2, device=dev)[1:-1][:, None]
    pts = []
    n = len(order)
    for e in edges_keep:
        i, j = order[e], order[(e + 1) % n]
        pts.append((1 - s) * X[i][None] + s * X[j][None])
    return torch.cat(pts, 0)


def grad_norm(model, P):
    P = P.clone().requires_grad_(True)
    t = model(P)
    g, = torch.autograd.grad(t.sum(), P, create_graph=True)
    return torch.sqrt((g ** 2).sum(1) + 1e-12)


def pgd_deviation(model, X, eps, steps=20):
    with torch.no_grad():
        t0 = model(X)
    delta = (torch.rand_like(X) - 0.5) * 2 * eps / math.sqrt(2)
    for _ in range(steps):
        delta.requires_grad_(True)
        obj = (1 - torch.cos(model(X + delta) - t0)).sum()
        g, = torch.autograd.grad(obj, delta)
        with torch.no_grad():
            delta = delta + (eps / 4) * g / (g.norm(dim=1, keepdim=True) + 1e-12)
            nrm = delta.norm(dim=1, keepdim=True)
            delta = delta * torch.clamp(eps / (nrm + 1e-12), max=1.0)
    with torch.no_grad():
        return torch.abs(torch.atan2(torch.sin(model(X + delta) - t0), torch.cos(model(X + delta) - t0)))


def run(method, lam, seed, n=64, steps=3000, n_test=4000, kappa=0.7):
    rng = np.random.default_rng(seed)
    ang = sample_angles(rng, n, kappa=kappa)
    order = np.argsort(ang)
    X = np.c_[np.cos(ang), np.sin(ang)]
    Ls, kopt = lstar_exact(X, ang)
    z = np.mod(ang, TWO_PI) + TWO_PI * kopt
    # optimal twist transversal: consecutive (angular order) edges where the optimal lift is wild
    wild_opt = []
    for e in range(n):
        i, j = order[e], order[(e + 1) % n]
        if abs((z[j] - z[i]) - wrap(ang[j] - ang[i])) > math.pi:
            wild_opt.append(e)
    gaps = np.array([wrap(ang[order[(e + 1) % n]] - ang[order[e]]) for e in range(n)])
    gaps[gaps < 0] += TWO_PI
    e_big = int(np.argmax(gaps))
    chords = 2 * np.sin(np.minimum(gaps, TWO_PI - gaps) / 2)
    L0 = 2.0 * float(np.median(np.abs(gaps) / chords))
    ate = sample_angles(rng, n_test, kappa=kappa)
    Xte = np.c_[np.cos(ate), np.sin(ate)]
    torch.manual_seed(seed)
    model = Net().to(dev)
    wd = lam if method == "weight_decay" else 0.0
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    Xg = torch.tensor(X, dtype=torch.float32, device=dev)
    thg = torch.tensor(ang, dtype=torch.float32, device=dev)
    zg = torch.tensor(z - TWO_PI * np.round(z.mean() / TWO_PI), dtype=torch.float32, device=dev)
    Xteg = torch.tensor(Xte, dtype=torch.float32, device=dev)
    keep_all = list(range(n))
    keep_coh = [e for e in range(n) if e not in wild_opt]
    P_all = polygon_points(Xg, order, keep_all)
    P_coh = polygon_points(Xg, order, keep_coh)
    hist, t_fit = [], None
    for s in range(steps + 1):
        if s % 50 == 0 or s == steps:
            with torch.no_grad():
                err = torch.abs(torch.atan2(torch.sin(model(Xg) - thg), torch.cos(model(Xg) - thg)))
            me = float(err.max())
            hist.append((s, me, float(err.mean())))
            if t_fit is None and me < 0.05:
                t_fit = s
        if s == steps:
            break
        opt.zero_grad()
        if method.startswith("lift"):
            # global section first: regress the optimal lift z* = theta + 2 pi k* (Theorem 3.3)
            loss = 0.5 * ((model(Xg) - zg) ** 2).mean()
        else:
            loss = (1 - torch.cos(model(Xg) - thg)).mean()
        if method in ("grad_uniform", "lift_uniform"):
            loss = loss + lam * torch.relu(grad_norm(model, P_all) - L0).pow(2).mean()
        elif method in ("grad_cohomological", "lift_cohomological"):
            loss = loss + lam * torch.relu(grad_norm(model, P_coh) - L0).pow(2).mean()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        t_tr = model(Xg).cpu().numpy()
        t_te = model(Xteg).cpu().numpy()
    err_tr = np.abs(wrap(t_tr - ang))
    err_te = np.abs(wrap(t_te - ate))
    gte = grad_norm(model, Xteg).detach().cpu().numpy()
    # cut location of the trained model
    u = np.array([t_tr[order[(e + 1) % n]] - t_tr[order[e]] for e in range(n)])
    de = np.array([wrap(ang[order[(e + 1) % n]] - ang[order[e]]) for e in range(n)])
    wild_model = np.where(np.abs(u - de) > math.pi)[0].tolist()
    res = dict(method=method, lam=lam, seed=seed, Lstar=Ls, wild_opt=wild_opt, e_biggest_gap=e_big,
               wild_model=wild_model, cut_in_optimal=bool(set(wild_model) == set(wild_opt)),
               train_max_err=float(err_tr.max()), train_fit_frac=float((err_tr < 0.05).mean()),
               test_mean_err=float(err_te.mean()), test_gross=float((err_te > math.pi / 4).mean()),
               grad_median=float(np.median(gte)), grad_p90=float(np.percentile(gte, 90)),
               steps_to_fit=t_fit, hist=hist)
    res["L0"] = L0
    for eps in (0.02, 0.05):
        dev_ = pgd_deviation(model, Xteg, eps).cpu().numpy()
        res[f"nonrobust_eps{eps}"] = float((dev_ > 0.25).mean())
        res[f"robust_acc_eps{eps}"] = float(((dev_ <= 0.25) & (err_te <= 0.25)).mean())
    if seed == 0:
        grid = np.linspace(0, TWO_PI, 2001)
        G = torch.tensor(np.c_[np.cos(grid), np.sin(grid)], dtype=torch.float32, device=dev)
        with torch.no_grad():
            tg = model(G).cpu().numpy()
        np.savez(os.path.join(OUT, f"curve_{method}_{lam}.npz"), grid=grid, tg=tg, ang=ang, order=order,
                 wild_opt=np.array(wild_opt), wild_model=np.array(wild_model))
    return res


def main():
    if len(sys.argv) > 2 and sys.argv[2] == "lift":
        lams = {"lift_only": [0.0], "lift_uniform": [0.1, 1.0, 10.0], "lift_cohomological": [0.1, 1.0, 10.0]}
        fname = "cohreg_results_lift.json"
    else:
        lams = {"none": [0.0], "weight_decay": [1e-3, 1e-2, 1e-1],
                "grad_uniform": [0.1, 1.0, 10.0], "grad_cohomological": [0.1, 1.0, 10.0]}
        fname = "cohreg_results.json"
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
    out = []
    for method, ls in lams.items():
        for lam in ls:
            R = [run(method, lam, s) for s in seeds]
            out += R
            f = lambda k: np.mean([r[k] for r in R])
            fit = [r["steps_to_fit"] for r in R]
            print(f"{method:18s} lam={lam:<6g} trainmax={f('train_max_err'):.3f} fitfrac={f('train_fit_frac'):.3f} "
                  f"test={f('test_mean_err'):.4f} gross={f('test_gross'):.4f} gmed={f('grad_median'):.2f} "
                  f"gp90={f('grad_p90'):.2f} nr05={f('nonrobust_eps0.05'):.4f} racc05={f('robust_acc_eps0.05'):.4f} "
                  f"cut_opt={sum(r['cut_in_optimal'] for r in R)}/{len(R)} fit_steps={fit}", flush=True)
            json.dump(out, open(os.path.join(OUT, fname), "w"))


if __name__ == "__main__":
    main()
