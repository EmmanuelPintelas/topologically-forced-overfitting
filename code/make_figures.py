"""Generate all figures and LaTeX tables for the paper from the saved results."""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cohom import TWO_PI, wrap

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "..", "results")
FIG = os.path.join(ROOT, "..", "outputs", "figures")
TAB = os.path.join(ROOT, "..", "outputs", "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "figure.dpi": 150,
                     "axes.spines.top": False, "axes.spines.right": False})
C_SCAL, C_VEC, C_TH, C_LB = "#c0392b", "#2471a3", "#222222", "#7d3c98"


def fig_orbit():
    import exp_orbit as EO
    R = json.load(open(os.path.join(RES, "orbit", "orbit_results.json")))
    n0 = 64
    canvas = EO.get_digit(7, 0)
    d = np.load(os.path.join(RES, "orbit", f"pred_scalar_n{n0}.npz"))
    dv = np.load(os.path.join(RES, "orbit", f"pred_vector_n{n0}.npz"))
    ang = d["ang"]
    Xtr = EO.render(canvas, ang).numpy()
    phis = np.linspace(0, TWO_PI, 721)[:-1]
    Xfine = EO.render(canvas, phis).numpy()
    mu = Xfine.mean(0)
    A1 = ((Xfine - mu) * np.cos(phis)[:, None]).sum(0); A1 /= np.linalg.norm(A1)
    B1 = ((Xfine - mu) * np.sin(phis)[:, None]).sum(0); B1 -= (B1 @ A1) * A1; B1 /= np.linalg.norm(B1)
    V2 = np.stack([A1, B1], 1)
    P = (Xfine - mu) @ V2
    Ptr = (Xtr - mu) @ V2
    t = d["pred_tr"]
    I = np.arange(n0); J = (I + 1) % n0
    u = t[J] - t[I]
    de = wrap(ang[J] - ang[I])
    wild = np.where(np.abs(u - de) > math.pi)[0]

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.35), gridspec_kw={"width_ratios": [1, 1.25, 1.1]})
    a = ax[0]
    a.plot(P[:, 0], P[:, 1], color="0.75", lw=0.8, zorder=1)
    sc = a.scatter(Ptr[:, 0], Ptr[:, 1], c=ang, cmap="hsv", s=10, zorder=3, vmin=0, vmax=TWO_PI)
    for e in wild:
        a.plot([Ptr[I[e], 0], Ptr[J[e], 0]], [Ptr[I[e], 1], Ptr[J[e], 1]], color="k", lw=4.0, zorder=5, solid_capstyle="round")
        mid = 0.5 * (Ptr[I[e]] + Ptr[J[e]]); a.annotate("cut", xy=mid, xytext=(mid[0] * 0.55, mid[1] * 0.55), fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    a.set_title("(a) orbit (1st harmonic), forced cut")
    a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
    a = ax[1]
    thte = d["thte"]
    a.plot(np.degrees(thte), np.degrees(np.mod(d["pred_te"], TWO_PI)), color=C_SCAL, lw=0.9, label="scalar head")
    a.plot(np.degrees(thte), np.degrees(np.mod(dv["pred_te"], TWO_PI)), color=C_VEC, lw=0.9, ls="--",
           label="vector head")
    a.scatter(np.degrees(ang), np.degrees(ang), s=5, color="k", zorder=4, label="training")
    a.set_xlabel("true rotation angle (deg)"); a.set_ylabel("prediction mod 360")
    a.set_xlim(0, 360); a.set_ylim(0, 360); a.set_xticks([0, 120, 240, 360]); a.set_yticks([0, 120, 240, 360])
    a.legend(loc="upper left", frameon=False)
    a.set_title(f"(b) predictions, $n={n0}$")
    a = ax[2]
    A = np.load(os.path.join(RES, "orbit", f"cone_absg_n{n0}.npy"))
    im = a.imshow(A, origin="lower", aspect="auto", extent=[0, 360, 0, 1], cmap="viridis", vmin=0, vmax=1.2)
    k = np.unravel_index(np.argmin(A), A.shape)
    a.plot(np.degrees(phis[k[1]]), np.linspace(0, 1, A.shape[0])[k[0]], "r*", ms=9)
    a.set_xlabel(r"orbit angle $\phi$ (deg)"); a.set_ylabel(r"cone parameter $s$")
    a.set_xticks([0, 120, 240, 360])
    a.set_title(r"(c) $|g|$ on cone filling")
    plt.colorbar(im, ax=a, fraction=0.046, pad=0.03)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "orbit.pdf"), bbox_inches="tight")
    plt.close(fig)

    # table
    ns = sorted(set(r["n"] for r in R))
    rows = []
    for n in ns:
        S = [r for r in R if r["n"] == n and r["head"] == "scalar"]
        V = [r for r in R if r["n"] == n and r["head"] == "vector"]
        f = lambda L, k: (np.mean([r[k] for r in L]), np.std([r[k] for r in L]))
        Ls = f(S, "Lstar"); Lm = f(S, "Lip_pair_model"); te_s = f(S, "test_mean_err"); te_v = f(V, "test_mean_err")
        Lv = f(V, "Lip_pair_model")
        ratio = np.mean([r["Lip_pair_model"] / r["Lstar"] for r in S])
        minratio = np.min([r["Lip_pair_model"] / r["Lstar"] for r in S])
        nw = np.mean([r["n_wild_orbit_edges"] for r in S])
        opt = sum(r["cut_at_largest_gap"] for r in S)
        zf = sum(1 for r in V if r["cone_zero_s"] is not None)
        wind = sum(1 for r in V if r["winding_g_on_orbit"] == 1)
        rows.append(f"{n} & {Ls[0]:.3f}$\\pm${Ls[1]:.3f} & {Lm[0]:.3f}$\\pm${Lm[1]:.3f} & {minratio:.4f} & "
                    f"{nw:.0f} & {opt}/5 & {te_s[0]:.3f} & {Lv[0]:.3f} & {wind}/5 & {zf}/5 & {te_v[0]:.4f}\\\\")
    with open(os.path.join(TAB, "orbit_table.tex"), "w") as fh:
        fh.write("\n".join(rows))


def fig_scaling():
    p = os.path.join(RES, "extra", "orbit_scaling.json")
    R = json.load(open(os.path.join(RES, "orbit", "orbit_results.json")))
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5))
    a = ax[0]
    if os.path.exists(p):
        Sc = json.load(open(p))
        ns = sorted(set(r["n"] for r in Sc))
        m = [np.mean([r["Lstar"] for r in Sc if r["n"] == n]) for n in ns]
        cb = [np.mean([r["cut_bound"] for r in Sc if r["n"] == n]) for n in ns]
        lp = []  # L_pair was not computed for the largest n, which is therefore left out of its curve
        for n in ns:
            v = [r["Lpair"] for r in Sc if r["n"] == n and r.get("Lpair") is not None and np.isfinite(r["Lpair"])]
            lp.append(np.mean(v) if v else np.nan)
        a.loglog(ns, m, "o-", color=C_TH, ms=3.5, label=r"$L^\ast$ (exact)")
        a.loglog(ns, cb, ":", color="0.4", label=r"cut at largest gap")
        a.loglog(ns, lp, "s--", color="0.55", ms=3, label=r"$L_{\mathrm{pair}}$")
    nsn = sorted(set(r["n"] for r in R))
    for head, col, lab in [("scalar", C_SCAL, "scalar net"), ("vector", C_VEC, "vector net (R$^2$)")]:
        vals = [[r["Lip_pair_model"] for r in R if r["n"] == n and r["head"] == head] for n in nsn]
        a.errorbar(nsn, [np.mean(v) for v in vals], yerr=[np.std(v) for v in vals], fmt="^" if head == "scalar" else "v",
                   color=col, ms=4, capsize=2, lw=0.8, label=lab)
    a.set_xlabel("number of training rotations $n$"); a.set_ylabel("Lipschitz constant on data")
    a.legend(frameon=False, loc="upper left")
    a.set_title("(a) rotation orbit: forced Lipschitz growth")
    a = ax[1]
    rng = np.random.default_rng(0)
    from cohom import lstar_exact
    nn = [25, 50, 100, 200, 400, 800, 1600]
    vals = []
    for n in nn:
        v = []
        for rep in range(6 if n <= 800 else 3):
            phi = np.sort(rng.uniform(0, TWO_PI, size=n))
            gaps = np.diff(np.r_[phi, phi[0] + TWO_PI])
            gm = gaps.max()
            v.append(((TWO_PI - gm) / (2 * math.sin(gm / 2))) * math.log(n) / n)
        vals.append(v)
    a.errorbar(nn, [np.mean(v) for v in vals], yerr=[np.std(v) for v in vals], fmt="o-", color=C_TH, ms=3.5, capsize=2)
    a.axhline(1.0, color="0.5", ls="--", lw=0.8)
    a.set_xscale("log")
    a.set_xlabel("$n$ (uniform points on the unit circle)"); a.set_ylabel(r"$L^\ast\,\log n\,/\,n$")
    a.set_title(r"(b) circle: $L^\ast=(n/\log n)(1+o_{\mathbb{P}}(1))$")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "scaling.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_noise():
    R = json.load(open(os.path.join(RES, "noise2d", "noise2d_results.json")))
    MC = json.load(open(os.path.join(RES, "extra", "vortex_mc.json")))
    fig = plt.figure(figsize=(6.4, 4.6))
    gs = fig.add_gridspec(2, 2, hspace=0.6, wspace=0.55)
    a = fig.add_subplot(gs[0, 0])
    e = np.array([r["eta"] for r in MC]); N = MC[0]["n_tris"]
    a.errorbar(e, [r["V_mean"] / N for r in MC], yerr=[r["V_std"] / N for r in MC], fmt="o", color=C_TH, ms=3.5,
               capsize=2, label="Monte Carlo")
    ee = np.linspace(0, 0.52, 100)
    spread = MC[0]["mean_clean_spread"]
    a.plot(ee, (3 * ee**2 - 2 * ee**3) / 4 + 3 * ee * (1 - ee) ** 2 * spread / TWO_PI, color=C_SCAL, lw=1,
           label="exact law")
    a.plot(ee, (3 * ee**2 - 2 * ee**3) / 4, color="0.5", ls="--", lw=1, label=r"limit $(3\eta^2-2\eta^3)/4$")
    a.set_xlabel(r"noise rate $\eta$"); a.set_ylabel("vortex fraction")
    a.legend(frameon=False, loc="upper left")
    a.set_title("(a) vortex law")
    a = fig.add_subplot(gs[0, 1])
    etas = sorted(set(r["eta"] for r in R))
    sc = [r for r in R if r["head"] == "scalar"]
    for key, col, lab, mk in [("eta_hat", "0.5", "limit-law estimator", "s"), ("eta_hat_corrected", C_SCAL, "corrected", "o")]:
        m = [np.mean([r[key] for r in sc if r["eta"] == q]) for q in etas]
        s = [np.std([r[key] for r in sc if r["eta"] == q]) for q in etas]
        a.errorbar(etas, m, yerr=s, fmt=mk, color=col, ms=3.5, capsize=2, label=lab)
    a.plot([0, 0.32], [0, 0.32], color="k", lw=0.6)
    a.set_xlabel(r"true $\eta$"); a.set_ylabel(r"$\hat\eta$ from topology")
    a.legend(frameon=False, loc="upper left")
    a.set_title("(b) noise-rate estimation")
    a = fig.add_subplot(gs[1, 0])
    for q, col in zip(etas[1:], plt.cm.viridis(np.linspace(0.1, 0.9, len(etas) - 1))):
        S = [r for r in R if r["head"] == "scalar" and r["eta"] == q]
        lb = np.mean([r["vortex_wild_lb"] for r in S])
        steps = [l["step"] for l in S[0]["log"]]
        w = np.mean([[l["n_wild"] for l in r["log"]] for r in S], 0)
        a.plot(np.array(steps) + 1, w / max(lb, 1), color=col, lw=1, label=fr"$\eta={q}$")
    a.axhline(1.0, color="k", ls="--", lw=0.8)
    a.set_xscale("log")
    a.set_xlabel("training step + 1"); a.set_ylabel(r"#wild edges / $\lceil V/2\rceil$")
    a.legend(frameon=False, ncol=2, fontsize=6.5)
    a.set_title("(c) cuts nucleate (scalar head)")
    a = fig.add_subplot(gs[1, 1])
    q = 0.2
    for head, col, key in [("scalar", C_SCAL, "n_wild"), ("vector", C_VEC, None)]:
        S = [r for r in R if r["head"] == head and r["eta"] == q]
        steps = [l["step"] for l in S[0]["log"]]
        te = np.mean([[l["test_err"] for l in r["log"]] for r in S], 0)
        a.plot(np.array(steps) + 1, te, color=col, lw=1, label=f"test error, {head}")
    a.set_xscale("log")
    a.set_xlabel("training step + 1"); a.set_ylabel("mean test error (rad)")
    a2 = a.twinx()
    S = [r for r in R if r["head"] == "vector" and r["eta"] == q]
    z = np.mean([[l["zeros_pos"] + l["zeros_neg"] for l in r["log"]] for r in S], 0)
    a2.plot(np.array(steps) + 1, z, color=C_VEC, ls=":", lw=1.2, label="zeros of $g$ (vector)")
    S = [r for r in R if r["head"] == "scalar" and r["eta"] == q]
    w = np.mean([[l["n_wild"] for l in r["log"]] for r in S], 0)
    a2.plot(np.array(steps) + 1, w, color=C_SCAL, ls=":", lw=1.2, label="wild edges (scalar)")
    a2.set_ylabel("defect count")
    a2.spines["right"].set_visible(True)
    for ax in (a, a2):  # headroom above the curves for the legend, so that it covers no data
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.45 * (hi - lo))
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, frameon=False, fontsize=6.2, loc="upper center", ncol=2, columnspacing=0.7,
             handlelength=1.2, handletextpad=0.5)
    a.set_title(r"(d) memorisation ($\eta=0.2$)")
    fig.savefig(os.path.join(FIG, "noise.pdf"), bbox_inches="tight")
    plt.close(fig)

    rows = []
    for q in etas:
        S = [r for r in R if r["head"] == "scalar" and r["eta"] == q]
        V = [r for r in R if r["head"] == "vector" and r["eta"] == q]
        m = lambda L, k: np.mean([r[k] for r in L])
        lastm = lambda L, k: np.mean([r["log"][-1][k] for r in L])
        bestm = lambda L: np.mean([min(l["test_err"] for l in r["log"]) for r in L])
        zeros = np.mean([r["log"][-1]["zeros_pos"] + r["log"][-1]["zeros_neg"] for r in V])
        rows.append(f"{q:.2f} & {m(S,'n_vortices'):.1f} & {m(S,'V_expected_exact'):.1f} & {m(S,'eta_hat_corrected'):.3f} & "
                    f"{m(S,'Lstar_G'):.0f} & {m(S,'L_coh'):.0f} & {max(0.0, m(S,'spectral_wild_lb')):.1f} & {m(S,'vortex_wild_lb'):.1f} & "
                    f"{lastm(S,'n_wild'):.1f} & {zeros:.1f} & {bestm(S):.3f}/{lastm(S,'test_err'):.3f} & "
                    f"{bestm(V):.3f}/{lastm(V,'test_err'):.3f}\\\\")
    with open(os.path.join(TAB, "noise_table.tex"), "w") as fh:
        fh.write("\n".join(rows))


if __name__ == "__main__":
    fig_orbit()
    fig_scaling()
    fig_noise()
    print("done")
