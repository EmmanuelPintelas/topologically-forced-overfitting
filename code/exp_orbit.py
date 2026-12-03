"""Experiment A: noise-free twisted target.  Rotation orbit of an MNIST digit, label = rotation angle.

Scalar head (real output t, periodic loss) must contain a wild edge (cut) whose slope >= L*;
vector head (output g in R^2) stays Lipschitz-bounded but must vanish on every filling of the orbit.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms.functional as TF

from cohom import TWO_PI, lip_pair_circle, lip_pair_real, lstar_exact, pairwise_dist, wrap

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "..", "results", "orbit")
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CANVAS = 40


def get_digit(label=7, index=0):
    ds = torchvision.datasets.MNIST(os.path.join(ROOT, "data"), train=True, download=True)
    idx = [i for i, y in enumerate(ds.targets.tolist()) if y == label][index]
    img = ds.data[idx].float() / 255.0
    canvas = torch.zeros(CANVAS, CANVAS)
    o = (CANVAS - 28) // 2
    canvas[o:o + 28, o:o + 28] = img
    return canvas


def render(canvas, angles):
    """Rotate canvas by each angle (radians, counter-clockwise); returns (N, CANVAS*CANVAS)."""
    out = []
    for a in angles:
        r = TF.rotate(canvas[None], float(np.degrees(a)), interpolation=TF.InterpolationMode.BILINEAR)
        out.append(r.reshape(-1))
    return torch.stack(out)


class MLP(nn.Module):
    def __init__(self, din, dout, width=512, depth=2):
        super().__init__()
        layers, d = [], din
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU()]
            d = width
        layers += [nn.Linear(d, dout)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train(model, X, th, head, steps=4000, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    target = torch.stack([torch.cos(th), torch.sin(th)], 1)
    for s in range(steps):
        opt.zero_grad()
        out = model(X)
        if head == "scalar":
            loss = (1 - torch.cos(out[:, 0] - th)).mean()
        else:
            loss = ((out - target) ** 2).sum(1).mean()
        loss.backward()
        opt.step()
        sched.step()
    return float(loss)


def predict_angle(model, X, head):
    with torch.no_grad():
        out = model(X)
    if head == "scalar":
        return out[:, 0].cpu().numpy(), None
    g = out.cpu().numpy()
    return np.arctan2(g[:, 1], g[:, 0]), g


def circ_err(a, b):
    return np.abs(wrap(np.asarray(a) - np.asarray(b)))


def run(n, seed, head, canvas, Xte, thte, steps):
    rng = np.random.default_rng(seed)
    ang = np.sort(rng.uniform(0, TWO_PI, size=n))
    Xtr = render(canvas, ang)
    Xn = Xtr.numpy().astype(np.float64)
    D = pairwise_dist(Xn)
    Ls, kopt = lstar_exact(Xn, ang, D=D)
    Lp = lip_pair_circle(ang, D)
    torch.manual_seed(seed)
    model = MLP(Xtr.shape[1], 1 if head == "scalar" else 2).to(dev)
    Xg = Xtr.to(dev)
    thg = torch.tensor(ang, dtype=torch.float32, device=dev)
    t0 = time.time()
    loss = train(model, Xg, thg, head, steps=steps)
    t_train = time.time() - t0
    pred_tr, gtr = predict_angle(model, Xg, head)
    pred_te, gte = predict_angle(model, Xte.to(dev), head)
    tr_err = circ_err(pred_tr, ang)
    te_err = circ_err(pred_te, thte)
    res = dict(n=n, seed=seed, head=head, Lstar=Ls, Lpair_labels=Lp, train_loss=loss,
               train_max_err=float(tr_err.max()), test_mean_err=float(te_err.mean()),
               test_max_err=float(te_err.max()), frac_test_err_gt_halfpi=float((te_err > math.pi / 2).mean()),
               t_train=t_train)
    # consecutive orbit edges (cyclic)
    I = np.arange(n)
    J = (I + 1) % n
    de = wrap(ang[J] - ang[I])
    d = D[I, J]
    if head == "scalar":
        t = pred_tr
        res["Lip_pair_model"] = lip_pair_real(t, D)
        u = t[J] - t[I]
        wild = np.abs(u - de) > math.pi
        res["n_wild_orbit_edges"] = int(wild.sum())
        res["wild_edge_gaps"] = [float(wrap(ang[j] - ang[i])) for i, j in zip(I[wild], J[wild])]
        gaps = wrap(ang[J] - ang[I])
        res["largest_gap"] = float(gaps.max())
        res["cut_at_largest_gap"] = bool(wild[np.argmax(gaps)])
        # fine slope along the wild segment
        if wild.any():
            e = int(np.argmax(np.abs(u) * wild))
            s = torch.linspace(0, 1, 401, device=dev)[:, None]
            seg = (1 - s) * Xg[I[e]][None] + s * Xg[J[e]][None]
            with torch.no_grad():
                ts = model(seg)[:, 0].cpu().numpy()
            step = d[e] / 400
            res["max_local_slope_on_cut"] = float(np.max(np.abs(np.diff(ts))) / step)
            res["cut_edge_length"] = float(d[e])
            res["cut_segment_max_err_vs_endpoint_labels"] = float(np.max(np.minimum(
                circ_err(ts, ang[I[e]]), circ_err(ts, ang[J[e]]))))
        # test-error localisation: fraction of large-error test angles lying in wild gaps
        big = te_err > math.pi / 2
        if big.any() and wild.any():
            inside = np.zeros_like(big)
            for i, j in zip(I[wild], J[wild]):
                a0, a1 = ang[i], ang[j]
                if a1 < a0:
                    a1 += TWO_PI
                tt = np.mod(thte - a0, TWO_PI)
                inside |= tt <= (a1 - a0)
            res["frac_big_errors_in_cut_gaps"] = float((big & inside).sum() / big.sum())
    else:
        G = gtr
        res["Lip_pair_model"] = lip_pair_real(G[:, 0], D)  # placeholder; vector version below
        diff = np.linalg.norm(G[:, None, :] - G[None, :, :], axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            R = np.where(D > 0, diff / np.where(D > 0, D, 1), 0)
        res["Lip_pair_model"] = float(R.max())
        U = np.c_[np.cos(ang), np.sin(ang)]
        diffU = np.linalg.norm(U[:, None, :] - U[None, :, :], axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            RU = np.where(D > 0, diffU / np.where(D > 0, D, 1), 0)
        res["Kirszbraun_Lstar_R2"] = float(RU.max())
        # winding of g along the orbit polygon (fine sampling of each segment)
        tot = 0.0
        s = torch.linspace(0, 1, 33, device=dev)[:, None]
        for i, j in zip(I, J):
            seg = (1 - s) * Xg[i][None] + s * Xg[j][None]
            with torch.no_grad():
                gs = model(seg).cpu().numpy()
            a = np.arctan2(gs[:, 1], gs[:, 0])
            tot += float(np.sum(wrap(np.diff(a))))
        res["winding_g_on_orbit"] = int(round(tot / TWO_PI))
        # cone filling: x(s, phi) = (1-s) * mean + s * orbit(phi)
        mean = Xg.mean(0, keepdim=True)
        phis = np.linspace(0, TWO_PI, 721)[:-1]
        Xphi = render(canvas, phis).to(dev)
        ss = np.linspace(0, 1, 201)
        minabs, wind = [], []
        for sv in ss:
            with torch.no_grad():
                gs = model((1 - sv) * mean + sv * Xphi).cpu().numpy()
            minabs.append(float(np.min(np.linalg.norm(gs, axis=1))))
            a = np.arctan2(gs[:, 1], gs[:, 0])
            wind.append(int(round(np.sum(wrap(np.diff(np.r_[a, a[0]]))) / TWO_PI)))
        wind = np.array(wind)
        res["cone_winding_s1"] = int(wind[-1])
        res["cone_winding_s0"] = int(wind[0])
        ch = np.where(np.diff(wind) != 0)[0]
        res["cone_zero_s"] = float(ss[ch[0]]) if len(ch) else None
        res["cone_min_abs_g"] = float(np.min(minabs))
        if seed == 0:
            np.save(os.path.join(OUT, f"cone_absg_n{n}.npy"), np.array([
                np.linalg.norm(model((1 - sv) * mean + sv * Xphi).detach().cpu().numpy(), axis=1)
                for sv in ss]))
    if seed == 0:
        np.savez(os.path.join(OUT, f"pred_{head}_n{n}.npz"), ang=ang, thte=thte, pred_te=pred_te,
                 pred_tr=pred_tr, kopt=kopt)
    return res


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    ns = [16, 32, 64, 128, 256]
    seeds = [0, 1, 2, 3, 4]
    canvas = get_digit(7, 0)
    thte = np.linspace(0, TWO_PI, 3601)[:-1]
    Xte = render(canvas, thte)
    allres = []
    for n in ns:
        for head in ["scalar", "vector"]:
            for seed in seeds:
                r = run(n, seed, head, canvas, Xte, thte, steps)
                allres.append(r)
                keys = ["n", "head", "seed", "Lstar", "Lip_pair_model", "train_max_err", "test_mean_err"]
                extra = ["n_wild_orbit_edges", "cut_at_largest_gap"] if head == "scalar" else [
                    "winding_g_on_orbit", "cone_zero_s", "cone_min_abs_g"]
                print({k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k)) for k in keys + extra},
                      flush=True)
        with open(os.path.join(OUT, "orbit_results.json"), "w") as f:
            json.dump(allres, f, indent=1)


if __name__ == "__main__":
    main()
