"""Check of the K-class forced-confusion theorem (continuous Sperner lemma).

For K classes in R^{K-1}: random rainbow simplex sigma (K points, K distinct labels) plus extra labelled
points inside a box; an MLP is trained with cross-entropy to fit all labels.  We test the Sperner
condition on the boundary faces of sigma (only face classes predicted) and search for a point of total
confusion (P g = 0, all logits equal) inside sigma."""
import itertools
import json
import os

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "..", "results", "kclass")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(4)


def centred(g):
    return g - g.mean(1, keepdim=True)


def run(K, seed, n_extra=40, steps=3000, shape='random', noise=0.1):
    rng = np.random.default_rng(seed)
    D = K - 1
    if shape == 'regular':  # well-shaped simplex: regular simplex, randomly rotated, perturbed by 10%
        E = np.eye(K) - 1.0 / K
        U, _, _ = np.linalg.svd(E)
        V = E @ U[:, :D] * 1.5
        Q, _ = np.linalg.qr(rng.normal(size=(D, D)))
        V = V @ Q + 0.1 * rng.normal(size=(K, D))
    else:
        V = rng.normal(size=(K, D))  # rainbow simplex vertices
    Xe = rng.uniform(-2.5, 2.5, size=(n_extra, D))
    # extra points: label of the nearest simplex vertex (keeps classes spatially coherent), 10% random
    ye = np.argmin(((Xe[:, None, :] - V[None]) ** 2).sum(2), 1)
    flip = rng.uniform(size=n_extra) < noise
    ye[flip] = rng.integers(0, K, size=flip.sum())
    X = np.r_[V, Xe]; y = np.r_[np.arange(K), ye]
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(D, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, K))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    Xt = torch.tensor(X, dtype=torch.float32); yt = torch.tensor(y)
    for _ in range(steps):
        opt.zero_grad(); loss = nn.functional.cross_entropy(net(Xt), yt); loss.backward(); opt.step()
    with torch.no_grad():
        acc = float((net(Xt).argmax(1) == yt).float().mean())
    # Sperner condition on all proper faces
    viol = 0; tot = 0
    for r in range(1, K):
        for face in itertools.combinations(range(K), r):
            lam = rng.dirichlet(np.ones(r), size=4000)
            P = lam @ V[list(face)]
            with torch.no_grad():
                pred = net(torch.tensor(P, dtype=torch.float32)).argmax(1).numpy()
            viol += int((~np.isin(pred, face)).sum()); tot += len(P)
    # search for total confusion: dense barycentric sampling + projected refinement of |Pg|^2
    lam = rng.dirichlet(np.ones(K), size=200000)
    P = torch.tensor(lam @ V, dtype=torch.float32)
    with torch.no_grad():
        nrm = centred(net(P)).norm(dim=1)
    best = lam[torch.argsort(nrm)[:20].numpy()]
    Vt = torch.tensor(V, dtype=torch.float32)
    mins = []
    def newton(b):
        x = torch.tensor(b @ V, dtype=torch.float32)
        Bm = torch.tensor(np.linalg.svd(np.eye(K) - 1.0 / K)[0][:, :D], dtype=torch.float32)  # basis of Pi_K
        for _ in range(50):
            x = x.detach().requires_grad_(True)
            F = centred(net(x[None]))[0] @ Bm
            Jm = torch.autograd.functional.jacobian(lambda z: centred(net(z[None]))[0] @ Bm, x)
            try:
                step = torch.linalg.solve(Jm, F)
            except Exception:
                break
            x = x - step
        with torch.no_grad():
            lamx = np.linalg.lstsq(np.c_[V, np.ones(K)].T, np.r_[x.numpy(), 1.0], rcond=None)[0]
            return float(centred(net(x[None])).norm()), bool(lamx.min() >= -1e-6)
    newton_res = [newton(b) for b in best[:10]]
    inside = [v for v, ok in newton_res if ok]
    for b in best:
        w = torch.tensor(np.log(b + 1e-9), dtype=torch.float32, requires_grad=True)  # softmax param = interior
        o2 = torch.optim.Adam([w], lr=0.05)
        for _ in range(400):
            o2.zero_grad(); x = torch.softmax(w, 0) @ Vt
            val = centred(net(x[None])).norm() ** 2; val.backward(); o2.step()
        with torch.no_grad():
            x = torch.softmax(w, 0) @ Vt
            mins.append(float(centred(net(x[None])).norm()))
    with torch.no_grad():
        vert = centred(net(Vt)).norm(dim=1).numpy()
    return dict(K=K, seed=seed, train_acc=acc, sperner_violation_frac=viol / tot,
                min_Pg_inside=float(min(mins)), vertex_Pg_median=float(np.median(vert)),
                newton_min_inside=float(min(inside)) if inside else None, shape=shape, noise=noise, n_extra=n_extra,
                ratio=float(min(mins) / np.median(vert)))


if __name__ == "__main__":
    out = []
    for K in [3, 4, 5]:
        for cfg in [dict(shape='regular', n_extra=0, noise=0.0), dict(shape='regular', n_extra=40, noise=0.0),
                    dict(shape='random', n_extra=40, noise=0.1)]:
          for seed in range(5):
            r = run(K, seed, **cfg)
            out.append(r)
            print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    json.dump(out, open(os.path.join(OUT, "kclass.json"), "w"), indent=1)
