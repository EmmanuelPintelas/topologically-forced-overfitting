"""Zoomed field figure: scalar head (cuts = wild Delaunay edges) vs vector head (zeros of g),
for eta = 0.1, seed 0, same configuration as exp_noise2d."""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from cohom import TWO_PI, vorticity, wrap
from cohom_graph import delaunay_edges_and_tris
from exp_noise2d import RFFNet, clean_field

ROOT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(ROOT, "..", "outputs", "figures")
os.makedirs(FIG, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(head, X, th, seed, steps=4000):
    torch.manual_seed(seed)
    model = RFFNet(1 if head == "scalar" else 2, sigma=3.0, seed=seed).to(dev)
    Xg = torch.tensor(X, dtype=torch.float32, device=dev)
    thg = torch.tensor(th, dtype=torch.float32, device=dev)
    tgt = torch.stack([torch.cos(thg), torch.sin(thg)], 1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        opt.zero_grad()
        out = model(Xg)
        loss = (1 - torch.cos(out[:, 0] - thg)).mean() if head == "scalar" else ((out - tgt) ** 2).sum(1).mean()
        loss.backward(); opt.step(); sched.step()
    return model


def main(eta=0.1, seed=0, n=1500, win=(0.30, 0.65, 0.30, 0.65), res=500):
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n, 2))
    thc = np.mod(clean_field(X), TWO_PI)
    noisy = rng.uniform(size=n) < eta
    th = thc.copy()
    th[noisy] = rng.uniform(0, TWO_PI, size=noisy.sum())
    E, T = delaunay_edges_and_tris(X)
    vort = vorticity(th, T)
    x0, x1, y0, y1 = win
    xs = np.linspace(x0, x1, res); ys = np.linspace(y0, y1, res)
    G = np.stack(np.meshgrid(xs, ys, indexing="xy"), -1).reshape(-1, 2)
    Gt = torch.tensor(G, dtype=torch.float32, device=dev)
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.2))
    for k, head in enumerate(["scalar", "vector"]):
        model = train(head, X, th, seed)
        with torch.no_grad():
            g = model(Gt).cpu().numpy()
            out_tr = model(torch.tensor(X, dtype=torch.float32, device=dev)).cpu().numpy()
        a = ax[k]
        if head == "scalar":
            img = np.mod(g[:, 0], TWO_PI).reshape(res, res)
        else:
            img = np.mod(np.arctan2(g[:, 1], g[:, 0]), TWO_PI).reshape(res, res)
        a.imshow(img, origin="lower", extent=[x0, x1, y0, y1], cmap="hsv", vmin=0, vmax=TWO_PI,
                 interpolation="nearest")
        inwin = lambda P: (P[..., 0] > x0) & (P[..., 0] < x1) & (P[..., 1] > y0) & (P[..., 1] < y1)
        cen = X[T].mean(1)
        sel = (vort != 0) & inwin(cen)
        a.scatter(cen[sel, 0], cen[sel, 1], marker="o", s=34, facecolors="none", edgecolors="k", lw=1.0,
                  label="label vortex", zorder=5)
        m = inwin(X)
        a.scatter(X[m & ~noisy, 0], X[m & ~noisy, 1], s=2, c="k", zorder=4)
        a.scatter(X[m & noisy, 0], X[m & noisy, 1], s=9, marker="x", c="k", lw=0.8, zorder=4, label="noisy label")
        if head == "scalar":
            t = out_tr[:, 0]
            u = t[E[:, 1]] - t[E[:, 0]]
            de = wrap(th[E[:, 1]] - th[E[:, 0]])
            wild = np.abs(u - de) > math.pi
            for e in np.where(wild)[0]:
                p, q = X[E[e, 0]], X[E[e, 1]]
                if inwin(p) or inwin(q):
                    a.plot([p[0], q[0]], [p[1], q[1]], color="k", lw=2.0, zorder=6)
            a.plot([], [], color="k", lw=2.0, label="wild edge (cut)")
            print("scalar wild", int(wild.sum()), "vortices", int((vort != 0).sum())); a.set_title("(a) scalar head: cuts")
        else:
            ang = np.arctan2(g[:, 1], g[:, 0]).reshape(res, res)
            w = (wrap(ang[:-1, 1:] - ang[:-1, :-1]) + wrap(ang[1:, 1:] - ang[:-1, 1:])
                 + wrap(ang[1:, :-1] - ang[1:, 1:]) + wrap(ang[:-1, :-1] - ang[1:, :-1]))
            idx = np.rint(w / TWO_PI).astype(int)
            pp = np.argwhere(idx > 0); nn = np.argwhere(idx < 0)
            cx = lambda P: xs[P[:, 1]] + 0.5 * (xs[1] - xs[0])
            cy = lambda P: ys[P[:, 0]] + 0.5 * (ys[1] - ys[0])
            a.scatter(cx(pp), cy(pp), marker="^", s=26, c="w", edgecolors="k", lw=0.7, zorder=7, label="zero, index +1")
            a.scatter(cx(nn), cy(nn), marker="v", s=26, c="k", edgecolors="w", lw=0.7, zorder=7, label="zero, index $-1$")
            print("zeros in window", len(pp), len(nn)); a.set_title("(b) vector head: zeros of $g$")
        a.set_xlim(x0, x1); a.set_ylim(y0, y1)
        a.set_xticks([]); a.set_yticks([])
        a.legend(loc="lower left", fontsize=6, framealpha=0.85)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fields.pdf"), bbox_inches="tight")
    print("saved")


if __name__ == "__main__":
    main()
