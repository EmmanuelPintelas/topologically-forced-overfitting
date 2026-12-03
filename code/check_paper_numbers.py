"""Recompute every number that the paper quotes from the raw results, and check it.

    python check_paper_numbers.py            (from the code/ directory, or with any working directory)

The script reads the files in ../results.  For three claims it regenerates training sets from their seeds
(NumPy only, a few seconds).  Each output line gives PASS or FAIL, the place in the paper, the claim, and
the value recomputed from the raw results.  If ../outputs/published_tables.json exists, the generated
table rows in ../outputs/tables are also compared with the rows printed in the paper.

Wall-clock times (Table 5 and Sec. 7.7) depend on the machine and change from run to run.  They are compared
with results/extra/timings.json like every other number, so with the raw results of the paper they must match.
After a re-run, a time that differs from the paper is reported as TIME and does not count as a failure.  The
edge and triangle counts of the timing experiment are checked strictly.  The exit status is 1 if any claim
fails."""
import difflib
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "results")
OUTPUTS = os.path.join(HERE, "..", "outputs")
TWO_PI = 2 * math.pi
ROWS = []


def claim(where, text, value, ok):
    ROWS.append(("PASS" if ok else "FAIL", where, text, str(value)))


def timing(where, text, value, ok):
    """A wall-clock claim: a time that differs from the paper's run is reported as TIME, not as a failure."""
    ROWS.append(("PASS" if ok else "TIME", where, text, str(value)))


def load(*parts):
    with open(os.path.join(RES, *parts), encoding="utf-8") as f:
        return json.load(f)


def read_log(*parts):
    with open(os.path.join(RES, *parts), encoding="utf-8", errors="replace") as f:
        return f.read()


def grab(pattern, text, cast=float):
    m = re.search(pattern, text)
    if m is None:
        raise ValueError("pattern not found in log: " + pattern)
    return cast(m.group(1))


def same_rounded(x, printed):
    """True if x, rounded to the number of decimals of the printed string, equals the printed value."""
    nd = len(printed.split(".")[1]) if "." in printed else 0
    return abs(round(x, nd) - float(printed)) < 1e-9


# ----------------------------------------------------------------------------------------------------
def check_verification():
    W = "Table 1"
    s = read_log("verify", "verify_theorems_log.txt")
    n = grab(r"instances checked: (\d+)", s, int)
    claim(W, "lifting/loop duality tested on 230 random instances with n <= 6", n, n == 230)
    e = grab(r"L_bruteforce\| = ([0-9.eE+-]+)", s)
    claim(W, "lifting formula vs brute force: max. rel. error 9.4e-16", f"{e:.1e}", f"{e:.1e}" == "9.4e-16")
    e = grab(r"L_cycle_formula\| = ([0-9.eE+-]+)", s)
    claim(W, "loop duality vs exact threshold: max. rel. error 6.0e-11", f"{e:.1e}", f"{e:.1e}" == "6.0e-11")
    k = grab(r"is critical\): (\d+)", s, int)
    claim(W, "critical cycle of length >= 3 (L* > L_pair) in 61 of 230 instances", k, k == 61)
    k = grab(r"violations of lower bounds \(pairwise, L_coh\): (\d+)", s, int)
    claim(W, "L* >= L_coh and L* >= L_pair: 0 violations", k, k == 0)
    e1 = grab(r"max rel \|L\* - predicted\| = ([0-9.eE+-]+)", s)
    e2 = grab(r"max rel \|L_coh - L\*\| = ([0-9.eE+-]+)", s)
    claim(W, "regular n-gon, every n = 3..80: L* = closed formula and L* = L_coh",
          f"max. rel. errors {e1:.1e}, {e2:.1e}", e1 < 1e-8 and e2 < 1e-8)
    pm = grab(r"max pairwise = ([0-9.]+)", s)
    pe = grab(r"over even n = ([0-9.eE+-]+)", s)
    claim(W, "regular n-gon: L_pair <= pi/2, with equality for even n",
          f"max. {pm:.6f}; even n: |L_pair - pi/2| <= {pe:.1e}", pm <= math.pi / 2 + 1e-9 and pe < 1e-9)

    s = read_log("verify", "verify2_log.txt")
    F = {int(w): tuple(map(float, r)) for w, *r in
         re.findall(r"W=(\d+)\s+L\*=\s*([0-9.]+)\s+L_coh=\s*([0-9.]+)\s+L_pair=\s*([0-9.]+)\s+ratio=\s*([0-9.]+)", s)}
    ok = all(abs(F[w][0] - TWO_PI * w) < 1e-3 and abs(F[w][1] - TWO_PI) < 1e-3 and abs(F[w][3] - w) < 1e-3
             for w in (1, 2, 3))
    claim(W, "funnels W = 1, 2, 3 (d = 1, m = 200): L* = 2 pi W, L_coh = 2 pi, L*/max(L_pair, L_coh) = W",
          ", ".join(f"W={w}: {F[w][0]:.4f}/{F[w][1]:.4f}" for w in (1, 2, 3)), ok)
    claim("Sec. 7.1", "funnels W = 4, 5 with the same detour: ratio below W (cutting the detour is cheaper)",
          ", ".join(f"W={w}: {F[w][3]:.3f}" for w in (4, 5)), F[4][3] < 4 and F[5][3] < 5)
    k = grab(r"L\*_G = L\* \(relative tolerance 1e-6\) in (\d+)/20", s, int)
    claim(W, "Delaunay graphs, 20 instances with n = 120: L*_G = L* in 20/20", f"{k}/20", k == 20)
    m = re.search(r"violations: (\d+) / (\d+)", s)
    claim(W, "spectral bound vs brute-force frustration index: 0 violations on 60 graphs",
          f"{m.group(1)} / {m.group(2)}", m.group(1) == "0" and m.group(2) == "60")
    z = [float(x) for x in re.findall(r"\|emp-pred\|/s\.e\.=([0-9.]+)", s)]
    claim(W, "vortex law, 4e5 random triangles per eta (5 values): deviation <= 2.5 s.e.",
          f"max. {max(z):.2f} s.e.", len(z) == 5 and max(z) <= 2.5)
    MC = load("extra", "vortex_mc.json")
    z = [abs(r["V_mean"] - r["V_expected"]) / (r["V_std"] / math.sqrt(400)) for r in MC]
    claim(W, "vortex law on a fixed triangulation, 400 noise draws per eta: deviation <= 1.8 s.e.",
          f"max. {max(z):.2f} s.e. over {len(z)} values of eta", max(z) <= 1.8)
    za = [(r["V_mean"] - r["V_asym"]) / (r["V_std"] / math.sqrt(400)) for r in MC]
    claim("Sec. 7.3", "the asymptotic law (3 eta^2 - 2 eta^3)/4 underestimates the vortex counts",
          f"by at least {min(za):.0f} s.e.", min(za) > 3)
    ef = grab(r"max rel \|L\* - \(2pi - phi_max\)/\(2 sin\(phi_max/2\)\)\| = ([0-9.eE+-]+)", s)
    claim(W, "circle, n = 50..800, 5 samples each: L* = (2 pi - phi_max)/(2 sin(phi_max/2))",
          f"max. rel. error {ef:.1e}", ef < 1e-8)
    v = [float(x) for x in re.findall(r"mean L\* x phi_max/2pi=([0-9.]+)", s)]
    claim(W, "circle: L* phi_max/(2 pi) -> 1 (0.92 -> 0.99)", " -> ".join(f"{x:.4f}" for x in v),
          len(v) == 5 and all(np.diff(v) > 0) and f"{v[0]:.2f}" == "0.92" and f"{v[-1]:.2f}" == "0.99")


# ----------------------------------------------------------------------------------------------------
def check_orbit():
    W = "Sec. 7.2"
    R = load("orbit", "orbit_results.json")
    S = [r for r in R if r["head"] == "scalar"]
    V = [r for r in R if r["head"] == "vector"]
    claim(W, "25 scalar runs (n = 16..256, five seeds each)", len(S), len(S) == 25)
    nw = sorted({r["n_wild_orbit_edges"] for r in S})
    claim(W, "every scalar network has exactly one wild edge along the orbit", nw, nw == [1])
    te = max(r["train_max_err"] for r in S)
    claim(W, "every scalar network interpolates (max. training error < 0.01 rad)", f"{te:.1e}", te < 0.01)
    ratio = [r["Lip_pair_model"] / r["Lstar"] for r in S]
    i = int(np.argmin(ratio))
    claim(W, "smallest ratio Lip/L* is 0.9992 ...", f"{ratio[i]:.4f}", f"{ratio[i]:.4f}" == "0.9992")
    claim(W, "... in a run with residual training error 5e-3 rad", f"{S[i]['train_max_err']:.2e}",
          f"{S[i]['train_max_err']:.0e}" == "5e-03")
    slack = [max(0.0, r["Lstar"] - r["Lip_pair_model"]) - 2 * r["train_max_err"] / r["cut_edge_length"] for r in S]
    claim(W, "Lip never falls below L* by more than 2 x (training error) / (length of the cut edge)",
          f"max. excess {max(slack):.1e}", max(slack) <= 0)
    dev = [abs(q - 1) for q, r in zip(ratio, S) if r["cut_at_largest_gap"] and r["n"] <= 32]
    claim(W, "cut in the largest gap and n <= 32: Lip = L* to six significant digits",
          f"max. rel. deviation {max(dev):.1e} ({len(dev)} runs)", max(dev) < 5e-6)
    other = [q for q, r in zip(ratio, S) if not r["cut_at_largest_gap"]]
    claim(W, "cut elsewhere: Lip larger than L*, by up to a factor 4.6", f"{min(other):.3f} .. {max(other):.4f}",
          min(other) > 1 and f"{max(other):.1f}" == "4.6")
    ns = sorted({r["n"] for r in S})
    te = [np.mean([r["test_mean_err"] for r in S if r["n"] == n]) for n in ns]
    lp = [np.mean([r["Lip_pair_model"] for r in S if r["n"] == n]) for n in ns]
    claim(W, "scalar head: mean test error decreases with n while the Lipschitz constant grows",
          "err " + ", ".join(f"{x:.3f}" for x in te) + "; Lip " + ", ".join(f"{x:.2f}" for x in lp),
          all(np.diff(te) < 0) and all(np.diff(lp) > 0))
    K = [r["Kirszbraun_Lstar_R2"] for r in V]
    dk = max(abs(r["Lip_pair_model"] / r["Kirszbraun_Lstar_R2"] - 1) for r in V)
    claim(W, "vector head: Lip on data = Kirszbraun constant (approx. 0.227) for all n",
          f"K in [{min(K):.4f}, {max(K):.4f}], max. rel. deviation {dk:.1e}",
          0.2255 <= min(K) and max(K) <= 0.2275 and dk < 1e-3)
    vt = [np.mean([r["test_mean_err"] for r in V if r["n"] == n]) for n in ns]
    claim(W, "vector head generalises better than the scalar head, for every n",
          ", ".join(f"{a:.4f}<{b:.3f}" for a, b in zip(vt, te)), all(a < b for a, b in zip(vt, te)))
    wp = sorted({r["winding_g_on_orbit"] for r in V})
    claim("Table 2", "g winds once along the training polygon in all 25 vector runs", wp, wp == [1])
    big = [r for r in V if r["n"] >= 32]
    w1 = sum(r["cone_winding_s1"] == 1 for r in big)
    zs = [r["cone_zero_s"] for r in big]
    claim(W, "n >= 32: g winds once along the orbit and a zero is found on its cone filling, in every run",
          f"{w1}/{len(big)}, {sum(z is not None for z in zs)}/{len(big)}",
          w1 == len(big) == 20 and all(z is not None for z in zs))
    claim(W, "... at depth s between 0.02 and 0.23", f"{min(zs):.3f} .. {max(zs):.3f}",
          round(min(zs), 2) == 0.02 and max(zs) <= 0.23)
    r0 = next(r for r in S if r["n"] == 64 and r["seed"] == 0)
    claim("Fig. 1", "n = 64, seed 0: the unique wild edge is not in the largest gap, so Lip > L*",
          f"Lip/L* = {r0['Lip_pair_model'] / r0['Lstar']:.3f}",
          r0["n_wild_orbit_edges"] == 1 and not r0["cut_at_largest_gap"] and r0["Lip_pair_model"] > r0["Lstar"])


def check_scaling():
    W = "Sec. 7.2, Fig. 2"
    O = load("extra", "orbit_scaling.json")
    lp = [r["Lpair"] for r in O if np.isfinite(r["Lpair"])]
    claim(W, "pairwise constant stays at approx. 0.32", f"{min(lp):.3f} .. {max(lp):.3f}",
          0.31 <= min(lp) and max(lp) <= 0.325)
    l4 = np.mean([r["Lstar"] for r in O if r["n"] == 4096])
    claim(W, "exact L* reaches approx. 12 at n = 4096 (mean of two orbits)", f"{l4:.2f}", round(l4) == 12)
    big = [abs(r["cut_bound"] - r["Lstar"]) / r["Lstar"] for r in O if r["n"] >= 32]
    claim(W, "n >= 32: the optimal cut lies in the largest angular gap", f"max. rel. deviation {max(big):.1e}",
          max(big) < 1e-6)
    s16 = [abs(r["cut_bound"] - r["Lstar"]) / r["Lstar"] for r in O if r["n"] == 16]
    claim(W, "n = 16: the two values differ by at most 1.6%", f"{100 * max(s16):.2f}%", 100 * max(s16) <= 1.6)
    fin = [r for r in O if np.isfinite(r["Lcoh"])]
    ok = all(abs(r["Lcoh"] - r["Lstar"]) <= r["Lstar"] - r["Lstar_lo"] for r in fin)
    claim(W, "L* = L_coh to bisection accuracy in every instance with n <= 2048",
          f"{len(fin)} instances, n up to {max(r['n'] for r in fin)}", ok and max(r["n"] for r in fin) == 2048)


# ----------------------------------------------------------------------------------------------------
def check_noise():
    W = "Sec. 7.3"
    N = load("noise2d", "noise2d_results.json")
    z = [r for r in N if r["eta"] == 0]
    ok = (all(r["n_vortices"] == 0 for r in z)
          and all(r["log"][-1]["n_wild"] == 0 for r in z if r["head"] == "scalar")
          and all(r["log"][-1]["zeros_pos"] + r["log"][-1]["zeros_neg"] == 0 for r in z if r["head"] == "vector"))
    claim(W, "eta = 0: no vortices, no wild edges, no zeros", "", ok)
    es = np.mean([r["log"][-1]["test_err"] for r in z if r["head"] == "scalar"])
    ev = np.mean([r["log"][-1]["test_err"] for r in z if r["head"] == "vector"])
    claim(W, "eta = 0: test errors 0.014 (scalar) and 0.007 (vector)", f"{es:.4f}, {ev:.4f}",
          f"{es:.3f}" == "0.014" and f"{ev:.3f}" == "0.007")
    sc = [r for r in N if r["eta"] > 0 and r["head"] == "scalar"]
    fr = [r["log"][-1]["vortex_tris_with_wild_edge_frac"] for r in sc]
    claim(W, "every vortex triangle carries a wild edge of the scalar network, in every run",
          f"min. fraction {min(fr)} over {len(fr)} runs", min(fr) == 1.0)
    q = [r["log"][-1]["n_wild"] / r["vortex_wild_lb"] for r in sc]
    claim(W, "number of wild edges between 1.5 and 2.5 times ceil(V/2) (mean 2.0)",
          f"{min(q):.2f} .. {max(q):.2f}, mean {np.mean(q):.3f}",
          min(q) >= 1.5 and max(q) <= 2.5 and f"{np.mean(q):.1f}" == "2.0")
    st = [min(r["log"], key=lambda e: e["test_err"])["step"] for r in N if r["eta"] > 0]
    claim(W, "test error smallest after 25-75 steps, in every noisy run", sorted(set(st)),
          min(st) >= 25 and max(st) <= 75)
    etas = sorted({r["eta"] for r in N if r["eta"] > 0})
    fs = [np.mean([r["log"][-1]["test_err"] for r in N if r["eta"] == e and r["head"] == "scalar"]) for e in etas]
    fv = [np.mean([r["log"][-1]["test_err"] for r in N if r["eta"] == e and r["head"] == "vector"]) for e in etas]
    claim(W, "the vector head ends with a smaller test error, for every eta > 0",
          ", ".join(f"{a:.3f}<{b:.3f}" for a, b in zip(fv, fs)), all(a < b for a, b in zip(fv, fs)))
    eh = [np.mean([r["eta_hat_corrected"] for r in sc if r["eta"] == e]) for e in etas]
    claim(W, "the corrected estimator recovers the noise rate (mean over seeds within 0.035)",
          ", ".join(f"{e}->{a:.3f}" for e, a in zip(etas, eh)), all(abs(a - e) <= 0.035 for a, e in zip(eh, etas)))
    # dense noise is detected pairwise: regenerate the 12 noisy training sets from their seeds
    from cohom import wrap
    from cohom_graph import delaunay_edges_and_tris
    from exp_noise2d import clean_field
    dev, rat = [], []
    for r in sc:
        rng = np.random.default_rng(r["seed"])
        X = rng.uniform(size=(r["n"], 2))
        th = np.mod(clean_field(X), TWO_PI)
        noisy = rng.uniform(size=r["n"]) < r["eta"]
        th[noisy] = rng.uniform(0, TWO_PI, size=noisy.sum())
        assert int(noisy.sum()) == r["n_noisy"]
        E, _ = delaunay_edges_and_tris(X)
        d = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
        lpg = float(np.max(np.abs(wrap(th[E[:, 1]] - th[E[:, 0]])) / d))
        dev.append(abs(r["Lstar_G"] / lpg - 1))
        rat.append(r["Lstar_G"] / r["L_coh"])
    claim(W, "dense noise: L*_G equals the largest slope along a Delaunay edge, in every run",
          f"max. rel. deviation {max(dev):.1e}", max(dev) < 1e-6)
    claim(W, "... and exceeds L_coh by a factor between 2 and 18", f"{min(rat):.1f} .. {max(rat):.1f}",
          min(rat) >= 2 and max(rat) <= 18)
    r = next(r for r in sc if r["eta"] == 0.1 and r["seed"] == 0)
    claim("Fig. 4", "eta = 0.1, seed 0: 50 wild edges of the scalar network, 45 label vortices",
          f"{r['log'][-1]['n_wild']}, {r['n_vortices']}", r["log"][-1]["n_wild"] == 50 and r["n_vortices"] == 45)


# ----------------------------------------------------------------------------------------------------
def check_coil():
    W = "Sec. 7.4"
    D = load("coil", "coil_diag.json")
    d72 = sorted([r for r in D if r["n"] == 72], key=lambda r: r["obj"])
    topo = [r for r in d72 if r["topological"]]
    ok = all(abs(r["Lstar"] - r["Lcoh"]) <= 1e-6 * r["Lstar"] and r["Lcoh"] > r["Lpair"] for r in topo)
    claim(W, "72 views: obstruction topological (L* = L_coh > L_pair) for 19 of the 20 objects", len(topo),
          len(topo) == 19 and ok)
    ex = [r for r in d72 if not r["topological"]]
    claim(W + ", Fig. 5", "the only pairwise threshold is that of object 19 (L* = L_pair > L_coh)",
          ", ".join(f"obj {r['obj']}: L*={r['Lstar']:.4f}, L_pair={r['Lpair']:.4f}, L_coh={r['Lcoh']:.4f}" for r in ex),
          [r["obj"] for r in ex] == [19] and abs(ex[0]["Lstar"] - ex[0]["Lpair"]) <= 1e-6 * ex[0]["Lstar"]
          and ex[0]["Lcoh"] < ex[0]["Lstar"])
    q = [r["Lstar"] / r["Lpair"] for r in d72]
    claim(W, "over all 20 objects: median L*/L_pair = 2.06, maximum 4.79", f"{np.median(q):.3f}, {max(q):.3f}",
          f"{np.median(q):.2f}" == "2.06" and f"{max(q):.2f}" == "4.79")
    claim("Introduction", "L* up to 4.8 times the pairwise constant", f"{max(q):.2f}", f"{max(q):.1f}" == "4.8")
    sep = sorted({int(round(r["pair_sep_deg"])) for r in d72})
    claim(W, "the worst pairwise conflict is always between views 175-180 degrees apart", sep,
          set(sep) <= {175, 180})
    top = sorted(r["obj"] for r in sorted(d72, key=lambda r: -r["Lstar"])[:3])
    claim(W, "nearly symmetric objects 15-17 have the largest thresholds", top, top == [15, 16, 17])
    L9 = {r["obj"]: r for r in D if r["n"] == 9}
    gl = np.median([r["Lstar"] / L9[r["obj"]]["Lstar"] for r in d72])
    gp = np.median([r["Lpair"] / L9[r["obj"]]["Lpair"] for r in d72])
    claim(W, "9 -> 72 views: the median threshold doubles, the pairwise constant grows by a third",
          f"x{gl:.2f}, x{gp:.2f}", 1.9 <= gl <= 2.1 and 1.28 <= gp <= 1.39)
    Nn = load("coil", "coil_nets.json")
    sc = [r for r in Nn if r["head"] == "scalar"]
    ve = [r for r in Nn if r["head"] == "vector"]
    claim(W, "all 60 scalar runs cut the training loop", f"{len(sc)} runs, min. #wild {min(r['n_wild'] for r in sc)}",
          len(sc) == 60 and min(r["n_wild"] for r in sc) >= 1)
    mr = min(r["Lip_pair_model"] / r["Lstar"] for r in sc)
    claim(W, "Lipschitz constant on the training set at least 1.12 L*", f"{mr:.4f}", mr >= 1.12)
    ws = sorted({r["n_wild"] for r in sc})
    claim(W, "number of wild edges odd, namely 1, 3, 5 or 11 (parity law)", ws, ws == [1, 3, 5, 11])
    ok = len(ve) == 60 and all(r["wind_s1"] == 1 and r["zero_s"] is not None for r in ve)
    claim(W, "all 60 vector runs: g winds once along the training polygon and vanishes on its cone filling",
          f"{sum(r['wind_s1'] == 1 for r in ve)}/{len(ve)}, {sum(r['zero_s'] is not None for r in ve)}/{len(ve)}", ok)
    es = np.mean([r["test_mean_err"] for r in sc])
    ev = np.mean([r["test_mean_err"] for r in ve])
    claim(W, "mean test error 0.032 rad (vector) versus 0.237 rad (scalar)", f"{ev:.4f}, {es:.4f}",
          f"{ev:.3f}" == "0.032" and f"{es:.3f}" == "0.237")
    claim("Sec. 8", "on COIL-20 the vector head reduces the test error sevenfold", f"x{es / ev:.2f}",
          6.5 <= es / ev < 7.5)
    J = load("coil", "coil_joint.json")
    js = sorted([r for r in J if r["head"] == "scalar"], key=lambda r: r["seed"])
    jv = sorted([r for r in J if r["head"] == "vector"], key=lambda r: r["seed"])
    tot = [r["n_wild_total"] for r in js]
    claim(W, "joint network on 720 images, scalar head: 76, 24 and 32 wild edges (three seeds)", tot,
          tot == [76, 24, 32])
    odd = all(len(r["wild_per_obj"]) == 20 and all(w % 2 == 1 for w in r["wild_per_obj"]) for r in js)
    claim(W + ", Introduction", "... every per-object count odd, hence at least one cut per loop and >= 20 in total",
          "", odd and min(tot) >= 20)
    zz = [r["n_obj_zero"] for r in jv]
    claim(W, "joint network, vector head: a zero inside each of the 20 loops, in each seed", zz, zz == [20, 20, 20])


# ----------------------------------------------------------------------------------------------------
def check_cohreg():
    W = "Sec. 7.5"
    C = load("cohreg", "cohreg_results.json") + load("cohreg", "cohreg_results_lift.json")

    def sel(m, l):
        return [r for r in C if r["method"] == m and r["lam"] == l]

    def mean(m, l, k):
        return float(np.mean([r[k] for r in sel(m, l)]))

    def nfit(m, l):
        return sum(r["steps_to_fit"] is not None for r in sel(m, l))

    def medfit(m, l):
        return float(np.median([r["steps_to_fit"] for r in sel(m, l) if r["steps_to_fit"] is not None]))

    def ncut(m, l):
        return sum(r["cut_in_optimal"] for r in sel(m, l))

    L0 = [r["L0"] for r in C]
    claim(W, "data-driven budget L0 approx. 2", f"{min(L0):.3f} .. {max(L0):.3f}", 1.95 <= min(L0) and max(L0) <= 2.05)
    from cohom import lcoh
    from exp_cohreg import sample_angles
    Ls = {r["seed"]: r["Lstar"] for r in sel("none", 0.0)}
    dev = []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        ang = sample_angles(rng, 64, kappa=0.7)
        dev.append(abs(lcoh(np.c_[np.cos(ang), np.sin(ang)], ang)[0] / Ls[seed] - 1))
    v = sorted(Ls.values())
    claim(W, "L* = L_coh on all eight training sets, between 8.9 and 15.9", f"{v[0]:.2f} .. {v[-1]:.2f}, "
          f"max. rel. deviation {max(dev):.1e}", max(dev) < 1e-6 and f"{v[0]:.1f}" == "8.9" and f"{v[-1]:.1f}" == "15.9")
    claim(W, "uniform penalty: no run interpolates, mean max. training error 2.4 rad",
          f"{nfit('grad_uniform', 1.0)}/8, {mean('grad_uniform', 1.0, 'train_max_err'):.3f}",
          nfit("grad_uniform", 1.0) == 0 and f"{mean('grad_uniform', 1.0, 'train_max_err'):.1f}" == "2.4")
    r5 = mean("grad_uniform", 1.0, "test_mean_err") / mean("none", 0.0, "test_mean_err")
    claim(W, "uniform penalty: fivefold larger test error", f"x{r5:.2f}", 4.5 <= r5 <= 5.5)
    worse = (mean("grad_uniform", 10.0, "train_max_err") > mean("grad_uniform", 1.0, "train_max_err")
             and mean("grad_uniform", 10.0, "test_mean_err") > mean("grad_uniform", 1.0, "test_mean_err")
             and mean("grad_uniform", 10.0, "robust_acc_eps0.05") < mean("grad_uniform", 1.0, "robust_acc_eps0.05"))
    claim(W, "increasing lambda from 1 to 10 makes the uniform penalty worse", "", worse)
    claim(W, "fixing the lift first does not help (lift + uniform)", f"{nfit('lift_uniform', 1.0)}/8 fit",
          nfit("lift_uniform", 1.0) == 0)
    m, l = "lift_cohomological", 1.0
    claim(W, "cohomological: fits every training set, cut on the optimal transversal in all runs",
          f"{nfit(m, l)}/8, {ncut(m, l)}/8", nfit(m, l) == 8 and ncut(m, l) == 8)
    claim(W + ", Introduction, Sec. 8", "cohomological converges faster: median 450 steps instead of 675",
          f"{medfit(m, l):.0f} vs {medfit('none', 0.0):.0f}", medfit(m, l) == 450 and medfit("none", 0.0) == 675)
    a, b = 100 * mean("none", 0.0, "nonrobust_eps0.05"), 100 * mean(m, l, "nonrobust_eps0.05")
    claim(W, "non-robust test points 13.9% -> 3.2%", f"{a:.2f}% -> {b:.2f}%", f"{a:.1f}" == "13.9" and f"{b:.1f}" == "3.2")
    a, b = 100 * mean("none", 0.0, "robust_acc_eps0.05"), 100 * mean(m, l, "robust_acc_eps0.05")
    claim(W + ", Introduction, Sec. 8", "robust accuracy 86.1% -> 96.6% (86% -> 97%)", f"{a:.2f}% -> {b:.2f}%",
          f"{a:.1f}" == "86.1" and f"{b:.1f}" == "96.6" and f"{a:.0f}" == "86" and f"{b:.0f}" == "97")
    a, b = mean(m, l, "test_mean_err"), mean("none", 0.0, "test_mean_err")
    claim(W, "cohomological mean test error slightly larger: 0.049 vs 0.043 rad", f"{a:.4f} vs {b:.4f}",
          f"{a:.3f}" == "0.049" and f"{b:.3f}" == "0.043")
    ra = [100 * mean(m, x, "robust_acc_eps0.05") for x in (0.1, 1.0, 10.0)]
    claim(W, "cohomological: insensitive to lambda = 0.1 .. 10 (robust accuracy, fit)",
          ", ".join(f"{x:.1f}%" for x in ra) + f"; fit {[nfit(m, x) for x in (0.1, 1.0, 10.0)]}",
          max(ra) - min(ra) < 1.0 and all(nfit(m, x) == 8 for x in (0.1, 1.0, 10.0)))
    a = 100 * mean("lift_only", 0.0, "robust_acc_eps0.05")
    claim(W, "the lift alone gives the optimal cut but no robustness",
          f"cut {ncut('lift_only', 0.0)}/8, robust acc. {a:.1f}%", ncut("lift_only", 0.0) == 8
          and a < 100 * mean("none", 0.0, "robust_acc_eps0.05"))
    claim(W, "transversal-free penalty without the lift: two of eight runs do not fit",
          f"{nfit('grad_cohomological', 1.0)}/8 fit", nfit("grad_cohomological", 1.0) == 6)
    d = 100 * (mean("weight_decay", 0.1, "robust_acc_eps0.05") - mean("none", 0.0, "robust_acc_eps0.05"))
    claim(W, "weight decay has almost no effect (robust accuracy within 1.5 points)", f"{d:+.1f} points", abs(d) < 1.5)


# ----------------------------------------------------------------------------------------------------
def check_kclass():
    W = "Sec. 7.6"
    K = load("kclass", "kclass.json")
    ok = [r for r in K if r["sperner_violation_frac"] == 0]
    bad = [r for r in K if r["sperner_violation_frac"] > 0]
    claim(W, "45 classifiers (K = 3, 4, 5; three configurations; five seeds)", len(K), len(K) == 45)
    good = all(r["newton_min_inside"] is not None and r["newton_min_inside"] < 1e-5 for r in ok)
    claim(W, "27 satisfy the Sperner condition, and Newton finds |Pg| < 1e-5 inside sigma for every one",
          f"{len(ok)}, max. |Pg| {max(r['newton_min_inside'] for r in ok):.1e}", len(ok) == 27 and good)
    rnd = [r for r in K if r["shape"] == "random"]
    reg = [r for r in bad if r["shape"] == "regular"]
    claim(W, "18 violate it: all 15 on random simplices with noise, and 3 on well-shaped simplices",
          f"{len(bad)} = {sum(r['shape'] == 'random' for r in bad)} random + {len(reg)} regular",
          len(bad) == 18 and len(rnd) == 15 and all(r in bad for r in rnd) and len(reg) == 3)
    claim(W, "no point of total confusion inside sigma for any violator", "",
          all(r["newton_min_inside"] is None for r in bad))
    q = [r["ratio"] for r in bad]
    claim(W, "for the violators, min |Pg| over sigma is 5-53% of its value at the vertices",
          f"{100 * min(q):.1f}% .. {100 * max(q):.1f}%", round(100 * min(q)) == 5 and round(100 * max(q)) == 53)


# ----------------------------------------------------------------------------------------------------
def check_timing():
    T = load("extra", "timings.json")
    printed = [  # dimension, n, m, kNN graph, L_coh, lambda_1 exactly as printed in Table 5
        (2, 10**3, "5.8e3", "0.06", "0.002", "0.08"), (2, 10**4, "5.7e4", "0.08", "0.006", "0.89"),
        (2, 10**5, "5.7e5", "0.86", "0.07", "37.5"), (2, 10**6, "5.7e6", "15.5", "1.14", "--"),
        (10, 10**3, "6.7e3", "0.04", "0.004", "0.03"), (10, 10**4, "6.5e4", "0.64", "0.03", "0.38"),
        (10, 10**5, "6.4e5", "15.1", "0.22", "5.5")]
    bad_m, bad_t, ratios = [], [], []
    for D, n, m, tk, tc, tl in printed:
        r = next(r for r in T if r["D"] == D and r["n"] == n and "m" in r)
        if f"{r['m']:.1e}".replace("e+0", "e") != m:
            bad_m.append((D, n))
        ok = (same_rounded(r["t_knn"], tk) and same_rounded(r["t_lcoh"], tc)
              and (("t_lambda" not in r) if tl == "--" else same_rounded(r["t_lambda"], tl)))
        if not ok:
            bad_t.append((D, n))
        ratios += [r["t_knn"] / float(tk), r["t_lcoh"] / float(tc)]
        if tl != "--" and "t_lambda" in r:
            ratios.append(r["t_lambda"] / float(tl))
    claim("Table 5", "edge counts m of the 7 graphs", "all match" if not bad_m else f"mismatch {bad_m}", not bad_m)
    timing("Table 5 (timing)", "all 21 time entries", "all match" if not bad_t else
           f"differ in rows {bad_t}; measured/printed from {min(ratios):.2f} to {max(ratios):.2f}", not bad_t)
    r = next(r for r in T if r["D"] == 2 and r["n"] == 10**6 and "m" in r)
    claim("Sec. 7.7", "Algorithm 1 is timed on 5.7e6 edges", f"{r['m']} edges", f"{r['m']:.1e}" == "5.7e+06")
    timing("Sec. 7.7 (timing)", "Algorithm 1 processes them in about one second", f"{r['t_lcoh']:.2f} s",
           0.5 <= r["t_lcoh"] <= 1.5)
    r = next(r for r in T if r.get("n_tris", 0) > 10**6)
    claim("Sec. 7.7", "vortex counting on 2e6 Delaunay triangles; uniform labels give 0.2498",
          f"{r['n_tris']} triangles, {r['frac']:.4f}", f"{r['n_tris']:.0e}" == "2e+06" and f"{r['frac']:.4f}" == "0.2498")
    timing("Sec. 7.7 (timing)", "vortex counting on these triangles takes 0.3 s", f"{r['t_vortex']:.2f} s",
           f"{r['t_vortex']:.1f}" == "0.3")
    tl = [r["t_lambda"] for r in T if r.get("n") == 10**5 and "t_lambda" in r]
    timing("Sec. 7.7 (timing)", "bottom eigenvalue for n = 1e5 in less than a minute", ", ".join(f"{x:.1f} s" for x in tl),
           len(tl) == 2 and max(tl) < 60)


def check_tables():
    path = os.path.join(OUTPUTS, "published_tables.json")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        pub = json.load(f)
    for name, rows in sorted(pub.items()):
        p = os.path.join(OUTPUTS, "tables", name)
        cur = open(p, encoding="utf-8").read() if os.path.exists(p) else ""
        same = cur.strip() == rows.strip()
        claim("Tables 2-4, 6", f"outputs/tables/{name} equals the rows printed in the paper",
              "identical" if same else "DIFFERENT (diff below)", same)
        if not same:
            sys.stdout.writelines(difflib.unified_diff(rows.strip().splitlines(True), cur.strip().splitlines(True),
                                                       "published/" + name, "generated/" + name))
            print()


def main():
    for f in (check_verification, check_orbit, check_scaling, check_noise, check_coil, check_cohreg,
              check_kclass, check_timing, check_tables):
        try:
            f()
        except Exception as e:  # a missing or malformed results file counts as a failure
            claim(f.__name__, "could not be evaluated", f"{type(e).__name__}: {e}", False)
    w = max(len(r[1]) for r in ROWS)
    for status, where, text, value in ROWS:
        print(f"{status}  {where:<{w}}  {text}" + (f"  [{value}]" if value else ""))
    nfail = sum(r[0] == "FAIL" for r in ROWS)
    ntime = sum(r[0] == "TIME" for r in ROWS)
    summary = f"\n{len(ROWS)} claims checked: {len(ROWS) - nfail - ntime} pass, {nfail} fail"
    if ntime:
        summary += (f", {ntime} wall-clock times differ from the paper's run (TIME lines; they depend on the "
                    "machine and are not counted as failures)")
    print(summary + ".")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
