"""Figures and tables for the COIL-20 and cohomological-regularisation experiments."""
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
os.makedirs(FIG, exist_ok=True)
TAB = os.path.join(ROOT, "..", "outputs", "tables")
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7.2,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False})
C_SCAL, C_VEC, C_COH, C_UNI, C_NONE = "#c0392b", "#2471a3", "#1e8449", "#d68910", "#555555"


def coil():
    diag = json.load(open(os.path.join(RES, "coil", "coil_diag.json")))
    nets = json.load(open(os.path.join(RES, "coil", "coil_nets.json")))
    joint = json.load(open(os.path.join(RES, "coil", "coil_joint.json")))
    d72 = [r for r in diag if r["n"] == 72]
    objs = [r["obj"] for r in d72]
    fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.45), gridspec_kw={"width_ratios": [1.45, 1, 1.1]})
    a = ax[0]
    xs = np.arange(20)
    a.bar(xs - 0.2, [r["Lstar"] for r in d72], 0.4, color="#333333", label=r"$L^\ast$")
    a.bar(xs + 0.2, [r["Lpair"] for r in d72], 0.4, color="#bbbbbb", label=r"$L_{\mathrm{pair}}$")
    for k, r in enumerate(d72):
        if not r["topological"]:
            a.annotate("pairwise", (k, r["Lstar"] + 0.05), ha="center", fontsize=6, rotation=90)
    a.set_xticks(xs); a.set_xticklabels(objs, fontsize=6)
    a.set_xlabel("COIL-20 object"); a.set_ylabel("threshold (72 views)")
    a.legend(frameon=False, loc="upper left")
    a.set_title("(a) topological vs pairwise obstruction")
    a = ax[1]
    for o in range(1, 21):
        R = sorted([r for r in diag if r["obj"] == o], key=lambda r: r["n"])
        a.plot([r["n"] for r in R], [r["Lstar"] / R[0]["Lstar"] for r in R], color="0.6", lw=0.7)
    ns = sorted(set(r["n"] for r in diag))
    med = [np.median([[r for r in diag if r["obj"] == o and r["n"] == n][0]["Lstar"] /
                      [r for r in diag if r["obj"] == o and r["n"] == 9][0]["Lstar"] for o in range(1, 21)]) for n in ns]
    medp = [np.median([[r for r in diag if r["obj"] == o and r["n"] == n][0]["Lpair"] /
                       [r for r in diag if r["obj"] == o and r["n"] == 9][0]["Lpair"] for o in range(1, 21)]) for n in ns]
    a.plot(ns, med, "o-", color="k", ms=3, label=r"$L^\ast$ (median)")
    a.plot(ns, medp, "s--", color="0.45", ms=3, label=r"$L_{\mathrm{pair}}$ (median)")
    a.set_xscale("log"); a.set_yscale("log")
    from matplotlib.ticker import NullFormatter, FixedLocator, FixedFormatter
    a.xaxis.set_major_locator(FixedLocator([9, 18, 36, 72])); a.xaxis.set_major_formatter(FixedFormatter(["9", "18", "36", "72"]))
    a.xaxis.set_minor_formatter(NullFormatter())
    a.yaxis.set_major_locator(FixedLocator([1, 2, 3])); a.yaxis.set_major_formatter(FixedFormatter(["1", "2", "3"]))
    a.yaxis.set_minor_formatter(NullFormatter())
    a.set_xlabel("views per object $n$"); a.set_ylabel("threshold / value at $n=9$")
    a.legend(frameon=False, loc="upper left")
    a.set_title("(b) growth with sampling density")
    a = ax[2]
    es = [np.mean([r["test_mean_err"] for r in nets if r["obj"] == o and r["head"] == "scalar"]) for o in objs]
    ev = [np.mean([r["test_mean_err"] for r in nets if r["obj"] == o and r["head"] == "vector"]) for o in objs]
    a.scatter(es, ev, s=14, color="k", zorder=3)
    lim = [0.005, 1.0]
    a.plot(lim, lim, color="0.6", lw=0.7)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(lim); a.set_ylim(lim)
    a.set_xlabel("test error, scalar head (rad)"); a.set_ylabel("test error, vector head (rad)")
    a.set_title("(c) cut vs blind spot")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "coil.pdf"), bbox_inches="tight")
    plt.close(fig)
    # appendix table, one row per object
    rows = []
    for r in d72:
        o = r["obj"]
        S = [q for q in nets if q["obj"] == o and q["head"] == "scalar"]
        V = [q for q in nets if q["obj"] == o and q["head"] == "vector"]
        r36 = [q for q in diag if q["obj"] == o and q["n"] == 36][0]
        rows.append(f"{o} & {r['Lpair']:.3f} & {r['Lcoh']:.3f} & {r['Lstar']:.3f} & {r['Lstar']/r['Lpair']:.2f} & "
                    f"{r36['Lstar']:.3f} & {min(q['Lip_pair_model'] for q in S)/S[0]['Lstar']:.2f} & "
                    f"{','.join(str(q['n_wild']) for q in S)} & {np.mean([q['test_mean_err'] for q in S]):.3f} & "
                    f"{sum(q['zero_s'] is not None for q in V)}/3 & {np.mean([q['test_mean_err'] for q in V]):.3f}\\\\")
    open(os.path.join(TAB, "coil_table.tex"), "w").write("\n".join(rows))
    # summary numbers for the text
    S_all = [q for q in nets if q["head"] == "scalar"]; V_all = [q for q in nets if q["head"] == "vector"]
    summ = dict(n_topological=sum(r["topological"] for r in d72),
                ratio_median=float(np.median([r["Lstar"] / r["Lpair"] for r in d72])),
                ratio_max=float(np.max([r["Lstar"] / r["Lpair"] for r in d72])),
                min_lip_ratio=float(min(q["Lip_pair_model"] / q["Lstar"] for q in S_all)),
                all_wild_odd=bool(all(q["n_wild"] % 2 == 1 for q in S_all)),
                vec_wind1=sum(q["wind_s1"] == 1 for q in V_all), vec_zero=sum(q["zero_s"] is not None for q in V_all),
                n_vec=len(V_all), err_scalar=float(np.mean([q["test_mean_err"] for q in S_all])),
                err_vector=float(np.mean([q["test_mean_err"] for q in V_all])),
                joint_wild=[q["n_wild_total"] for q in joint if q["head"] == "scalar"],
                joint_all_odd=bool(all(all(w % 2 == 1 for w in q["wild_per_obj"]) for q in joint if q["head"] == "scalar")),
                joint_min_per_obj=int(min(min(q["wild_per_obj"]) for q in joint if q["head"] == "scalar")),
                joint_vec=[(q["n_obj_wind1"], q["n_obj_zero"]) for q in joint if q["head"] == "vector"],
                joint_err=[(q["head"], round(q["test_mean_err"], 3)) for q in joint])
    json.dump(summ, open(os.path.join(RES, "coil", "summary.json"), "w"), indent=1)
    print(summ)


def cohreg():
    R = json.load(open(os.path.join(RES, "cohreg", "cohreg_results.json")))
    R += json.load(open(os.path.join(RES, "cohreg", "cohreg_results_lift.json")))
    # (a) is a tall panel on the left; (b) and (c) are stacked on the right with their legends beside them
    fig = plt.figure(figsize=(7.3, 4.0), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.3])
    a = fig.add_subplot(gs[:, 0])
    show = [("none", 0.0, C_NONE, "no regulariser"), ("grad_uniform", 1.0, C_UNI, "uniform Lipschitz penalty"),
            ("lift_cohomological", 1.0, C_COH, "cohomological regulariser")]
    step = 2 * math.pi * 1.45  # vertical offset between the three curves; the gaps between them hold the labels
    for k, (m, l, c, lab) in enumerate(show):
        F = np.load(os.path.join(RES, "cohreg", f"curve_{m}_{l}.npz"))
        keep = F["grid"] < TWO_PI - 1e-9  # the last grid point, 2 pi, is the first one again
        g, tg = F["grid"][keep], np.mod(F["tg"][keep], TWO_PI)
        off = step * k
        a.plot(np.degrees(g), np.degrees(tg + off), ".", ms=0.6, color=c)
        # label just above the upper right end of its own curve, where no other curve passes
        a.text(358, np.degrees(off + TWO_PI) + 45, lab, color=c, fontsize=7.2, ha="right", va="bottom")
        a.scatter(np.degrees(F["ang"]), np.degrees(np.mod(F["ang"], TWO_PI) + off), s=4, color="k", zorder=3)
    a.set_xlabel("angle on the circle (deg)"); a.set_ylabel("prediction mod 360 (offset)")
    a.set_yticks([]); a.set_xticks([0, 90, 180, 270, 360])
    a.set_ylim(-20, np.degrees(2 * step + TWO_PI) + 130)
    a.set_title("(a) predictions (seed 0)")
    a = fig.add_subplot(gs[0, 1])
    lam = [0.1, 1.0, 10.0]
    for m, c, lab, mk in [("grad_uniform", C_UNI, "uniform", "s"), ("lift_uniform", C_UNI, "lift + uniform", "x"),
                          ("grad_cohomological", C_COH, "transv.-free only", "^"),
                          ("lift_cohomological", C_COH, "cohomological", "o")]:  # names as in Table 4
        v = [np.mean([r["robust_acc_eps0.05"] for r in R if r["method"] == m and r["lam"] == l]) for l in lam]
        a.plot(lam, v, mk + ("-" if "lift" in m else "--"), color=c, ms=4, lw=1, label=lab)
    for m, ls, lab in [("none", ":", "none"), ("weight_decay", "-.", "weight decay (best)")]:
        v = max(np.mean([r["robust_acc_eps0.05"] for r in R if r["method"] == m and r["lam"] == l])
                for l in sorted(set(r["lam"] for r in R if r["method"] == m)))
        a.axhline(v, color=C_NONE, ls=ls, lw=1, label=lab)
    a.set_xscale("log"); a.set_xlabel(r"penalty strength $\lambda$"); a.set_ylabel(r"robust accuracy ($\varepsilon=0.05$)")
    a.set_ylim(0.795, 0.985)
    # six entries do not fit inside the axes at a readable size, so the legend goes beside them
    a.legend(frameon=False, fontsize=7.2, loc="center left", bbox_to_anchor=(1.02, 0.5), handlelength=2.2)
    a.set_title("(b) robustness")
    a = fig.add_subplot(gs[1, 1])
    for m, l, c, lab in [("none", 0.0, C_NONE, "none"), ("grad_uniform", 1.0, C_UNI, "uniform"),
                         ("lift_cohomological", 1.0, C_COH, "cohomological")]:
        H = np.array([[h[1] for h in r["hist"]] for r in R if r["method"] == m and r["lam"] == l])
        st = [h[0] for h in R[0]["hist"]]
        a.plot(st, np.median(H, 0), color=c, lw=1.2, label=lab)
    a.axhline(0.05, color="0.6", lw=0.6, ls="--")
    a.set_yscale("log"); a.set_xlabel("training step"); a.set_ylabel("max training error (rad)")
    a.legend(frameon=False, fontsize=7.2, loc="center left", bbox_to_anchor=(1.02, 0.5), handlelength=2.2)
    a.set_title("(c) convergence (median of 8)")
    fig.savefig(os.path.join(FIG, "cohreg.pdf"), bbox_inches="tight")
    plt.close(fig)
    rows = []
    cfg = [("none", 0.0, "none"), ("weight_decay", 0.1, "weight decay"),
           ("grad_uniform", 1.0, "uniform"), ("lift_uniform", 1.0, "lift $+$ uniform"),
           ("lift_only", 0.0, "lift only"), ("grad_cohomological", 1.0, "transv.-free only"),
           ("lift_cohomological", 1.0, r"\textbf{cohomological}")]
    for m, l, lab in cfg:
        S = [r for r in R if r["method"] == m and r["lam"] == l]
        f = lambda k: np.mean([r[k] for r in S])
        fit = [r["steps_to_fit"] for r in S]
        nfit = sum(x is not None for x in fit)
        medfit = np.median([x for x in fit if x is not None]) if nfit else float("nan")
        cut = sum(r["cut_in_optimal"] for r in S)
        rows.append(f"{lab} & {f('train_max_err'):.3f} & {nfit}/8 & "
                    + (f"{medfit:.0f}" if nfit else "--") +
                    f" & {cut}/8 & {f('test_mean_err'):.3f} & {100*f('test_gross'):.1f} & {f('grad_p90'):.1f} & "
                    f"{100*f('nonrobust_eps0.05'):.1f} & {100*f('robust_acc_eps0.05'):.1f}\\\\")
    open(os.path.join(TAB, "cohreg_table.tex"), "w").write("\n".join(rows))
    print("\n".join(rows))


if __name__ == "__main__":
    coil()
    cohreg()
