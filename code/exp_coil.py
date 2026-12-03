"""Experiment C: COIL-20 turntable poses (real images, label = pose angle).

Run from the code directory:  python -I exp_coil.py [diag|nets|joint|all]
(-I isolates the interpreter; this file adds its own directory to sys.path explicitly.)"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import torch

from cohom import TWO_PI, lcoh, lip_pair_circle, lip_pair_real, lstar_exact, pairwise_dist, wrap
from exp_orbit import MLP, train

OUT = os.path.join(HERE, "..", "results", "coil")
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA = np.load(os.path.join(HERE, "data", "coil20.npz"))
X64, ANG = DATA["x64"].astype(np.float64), DATA["angles"]


def diagnostics():
    out = []
    for o in range(20):
        for step in [8, 6, 4, 3, 2, 1]:
            idx = np.arange(0, 72, step)
            X, th = X64[o, idx], ANG[idx]
            D = pairwise_dist(X)
            Ls, k = lstar_exact(X, th, D=D)
            Lc, e = lcoh(X, th, D=D)
            Lp = lip_pair_circle(th, D)
            # which pair realises L_pair and its angular separation
            Dl = np.abs(wrap(th[None, :] - th[:, None]))
            with np.errstate(divide="ignore", invalid="ignore"):
                R = np.where(D > 0, Dl / np.where(D > 0, D, 1), 0)
            i, j = np.unravel_index(np.argmax(R), R.shape)
            rec = dict(obj=o + 1, n=len(idx), Lstar=Ls, Lcoh=Lc, Lpair=Lp,
                       pair_sep_deg=float(np.degrees(Dl[i, j])),
                       topological=bool(Lc > Lp * (1 + 1e-9)))
            out.append(rec)
        r72 = out[-1]
        print(f"obj{o+1:2d} n=72 L*={r72['Lstar']:.4f} Lcoh={r72['Lcoh']:.4f} Lpair={r72['Lpair']:.4f} "
              f"pair_sep={r72['pair_sep_deg']:.0f}deg topological={r72['topological']}", flush=True)
    json.dump(out, open(os.path.join(OUT, "coil_diag.json"), "w"), indent=1)
    return out


def cone_zero(model, Xtr_g, m=33, ns=101):
    """Cone filling of the training polygon from the mean image: winding of g along s-circles."""
    n = Xtr_g.shape[0]
    mean = Xtr_g.mean(0, keepdim=True)
    t = torch.linspace(0, 1, m + 1, device=dev)[:-1, None]
    P = torch.cat([(1 - t) * Xtr_g[i][None] + t * Xtr_g[(i + 1) % n][None] for i in range(n)], 0)
    winds, mins = [], []
    for s in np.linspace(0, 1, ns):
        with torch.no_grad():
            g = model((1 - s) * mean + s * P).cpu().numpy()
        a = np.arctan2(g[:, 1], g[:, 0])
        winds.append(int(round(np.sum(wrap(np.diff(np.r_[a, a[0]]))) / TWO_PI)))
        mins.append(float(np.min(np.linalg.norm(g, axis=1))))
    winds = np.array(winds)
    ch = np.where(np.diff(winds) != 0)[0]
    return dict(wind_s1=int(winds[-1]), wind_s0=int(winds[0]), zero_s=float(ch[0] / (ns - 1)) if len(ch) else None,
                min_abs_g=float(min(mins)))


def per_object_nets(seeds=(0, 1, 2), steps=3000):
    out = []
    tr_idx, te_idx = np.arange(0, 72, 2), np.arange(1, 72, 2)
    for o in range(20):
        Xtr, thtr = X64[o, tr_idx], ANG[tr_idx]
        Xte, thte = X64[o, te_idx], ANG[te_idx]
        D = pairwise_dist(Xtr)
        Ls, kopt = lstar_exact(Xtr, thtr, D=D)
        Lp = lip_pair_circle(thtr, D)
        n = len(tr_idx)
        I = np.arange(n); J = (I + 1) % n
        de = wrap(thtr[J] - thtr[I])
        Xg = torch.tensor(Xtr, dtype=torch.float32, device=dev)
        Xteg = torch.tensor(Xte, dtype=torch.float32, device=dev)
        thg = torch.tensor(thtr, dtype=torch.float32, device=dev)
        for head in ["scalar", "vector"]:
            for seed in seeds:
                torch.manual_seed(seed)
                model = MLP(Xtr.shape[1], 1 if head == "scalar" else 2).to(dev)
                train(model, Xg, thg, head, steps=steps)
                with torch.no_grad():
                    otr, ote = model(Xg).cpu().numpy(), model(Xteg).cpu().numpy()
                if head == "scalar":
                    ptr, pte = otr[:, 0], ote[:, 0]
                else:
                    ptr, pte = np.arctan2(otr[:, 1], otr[:, 0]), np.arctan2(ote[:, 1], ote[:, 0])
                rec = dict(obj=o + 1, head=head, seed=seed, Lstar=Ls, Lpair=Lp,
                           train_max_err=float(np.max(np.abs(wrap(ptr - thtr)))),
                           test_mean_err=float(np.mean(np.abs(wrap(pte - thte)))),
                           test_median_err=float(np.median(np.abs(wrap(pte - thte)))))
                if head == "scalar":
                    u = ptr[J] - ptr[I]
                    wild = np.abs(u - de) > math.pi
                    rec["n_wild"] = int(wild.sum())
                    rec["Lip_pair_model"] = lip_pair_real(ptr, D)
                else:
                    diff = np.linalg.norm(otr[:, None, :] - otr[None, :, :], axis=2)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        Rm = np.where(D > 0, diff / np.where(D > 0, D, 1), 0)
                    rec["Lip_pair_model"] = float(Rm.max())
                    rec.update(cone_zero(model, Xg))
                out.append(rec)
            S = [r for r in out if r["obj"] == o + 1 and r["head"] == head]
            msg = (f"obj{o+1:2d} {head:6s} L*={Ls:.3f} Lpair={Lp:.3f} LipModel={np.mean([r['Lip_pair_model'] for r in S]):.3f} "
                   f"test={np.mean([r['test_mean_err'] for r in S]):.3f} fit={max(r['train_max_err'] for r in S):.3f}")
            if head == "scalar":
                msg += f" wild={[r['n_wild'] for r in S]}"
            else:
                msg += f" wind={[r['wind_s1'] for r in S]} zero_s={[r['zero_s'] for r in S]}"
            print(msg, flush=True)
        json.dump(out, open(os.path.join(OUT, "coil_nets.json"), "w"), indent=1)
    return out


def joint(seeds=(0, 1, 2), steps=6000):
    """One network for all 20 objects: 20 disjoint twisted loops force >= 20 cuts."""
    tr_idx, te_idx = np.arange(0, 72, 2), np.arange(1, 72, 2)
    Xtr = X64[:, tr_idx].reshape(-1, X64.shape[2]); thtr = np.tile(ANG[tr_idx], 20)
    Xte = X64[:, te_idx].reshape(-1, X64.shape[2]); thte = np.tile(ANG[te_idx], 20)
    n = len(tr_idx)
    Xg = torch.tensor(Xtr, dtype=torch.float32, device=dev)
    Xteg = torch.tensor(Xte, dtype=torch.float32, device=dev)
    thg = torch.tensor(thtr, dtype=torch.float32, device=dev)
    out = []
    for head in ["scalar", "vector"]:
        for seed in seeds:
            torch.manual_seed(seed)
            model = MLP(Xtr.shape[1], 1 if head == "scalar" else 2, width=1024).to(dev)
            t0 = time.time()
            train(model, Xg, thg, head, steps=steps)
            with torch.no_grad():
                otr, ote = model(Xg).cpu().numpy(), model(Xteg).cpu().numpy()
            if head == "scalar":
                ptr, pte = otr[:, 0], ote[:, 0]
            else:
                ptr, pte = np.arctan2(otr[:, 1], otr[:, 0]), np.arctan2(ote[:, 1], ote[:, 0])
            rec = dict(head=head, seed=seed, t=time.time() - t0,
                       train_max_err=float(np.max(np.abs(wrap(ptr - thtr)))),
                       test_mean_err=float(np.mean(np.abs(wrap(pte - thte)))))
            if head == "scalar":
                wild_per_obj = []
                for o in range(20):
                    p = ptr[o * n:(o + 1) * n]
                    I = np.arange(n); J = (I + 1) % n
                    u = p[J] - p[I]
                    de = wrap(ANG[tr_idx][J] - ANG[tr_idx][I])
                    wild_per_obj.append(int((np.abs(u - de) > math.pi).sum()))
                rec["wild_per_obj"] = wild_per_obj
                rec["n_wild_total"] = int(sum(wild_per_obj))
            else:
                zs = []
                for o in range(20):
                    zs.append(cone_zero(model, Xg[o * n:(o + 1) * n], m=17, ns=51))
                rec["cone"] = zs
                rec["n_obj_wind1"] = int(sum(1 for z in zs if z["wind_s1"] == 1))
                rec["n_obj_zero"] = int(sum(1 for z in zs if z["zero_s"] is not None))
            out.append(rec)
            print({k: v for k, v in rec.items() if k != "cone"}, flush=True)
    json.dump(out, open(os.path.join(OUT, "coil_joint.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("diag", "all"):
        diagnostics()
    if which in ("nets", "all"):
        per_object_nets()
    if which in ("joint", "all"):
        joint()
