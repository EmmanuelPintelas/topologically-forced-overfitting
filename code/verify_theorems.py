"""Brute-force verification of the exact theorems on small random and structured instances."""
import math
import sys

import numpy as np

from cohom import (TWO_PI, lcoh, lip_pair_circle, lstar_bruteforce, lstar_cycle_formula,
                   lstar_exact, pairwise_dist)

rng = np.random.default_rng(0)


def check_instance(X, th, K=3, do_cycles=True):
    D = pairwise_dist(X)
    Le, k = lstar_exact(X, th)
    Lb, kb = lstar_bruteforce(X, th, K=K)
    Lp = lip_pair_circle(th, D)
    Lc, _ = lcoh(X, th, D=D)
    out = dict(Le=Le, Lb=Lb, Lp=Lp, Lc=Lc, boundary=bool(np.max(np.abs(kb - kb[0])) >= K))
    if do_cycles:
        Lcyc, cyc = lstar_cycle_formula(X, th)
        out["Lcyc"] = Lcyc
        out["cyc_len"] = len(cyc) if cyc is not None else 0
    return out


def main():
    n_trials = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    worst_exact = 0.0
    worst_cycle = 0.0
    nonpair = 0
    viol_lower = 0
    count = 0
    for trial in range(n_trials):
        n = rng.integers(3, 7)
        kind = trial % 3
        if kind == 0:  # fully random
            X = rng.uniform(size=(n, 2))
            th = rng.uniform(0, TWO_PI, size=n)
        elif kind == 1:  # noisy n-gon with winding labels
            ang = np.sort(rng.uniform(0, TWO_PI, size=n))
            X = np.c_[np.cos(ang), np.sin(ang)] + 0.05 * rng.normal(size=(n, 2))
            w = rng.integers(1, 3)
            th = np.mod(w * ang + 0.2 * rng.normal(size=n), TWO_PI)
        else:  # 3-D points, smooth labels plus a few flips
            X = rng.normal(size=(n, 3))
            th = np.mod(X @ rng.normal(size=3), TWO_PI)
            th[rng.integers(0, n)] += math.pi
        o = check_instance(X, th, K=3, do_cycles=(n <= 6))
        if o["boundary"]:
            continue  # brute force window too small; skip
        count += 1
        worst_exact = max(worst_exact, abs(o["Le"] - o["Lb"]) / max(1, o["Lb"]))
        if "Lcyc" in o:
            worst_cycle = max(worst_cycle, abs(o["Le"] - o["Lcyc"]) / max(1, o["Le"]))
            if o["cyc_len"] >= 3 and o["Lcyc"] > o["Lp"] * (1 + 1e-6):
                nonpair += 1
        if o["Lp"] > o["Le"] * (1 + 1e-9) or o["Lc"] > o["Le"] * (1 + 1e-9):
            viol_lower += 1
    print(f"instances checked: {count}")
    print(f"max rel |L_exact - L_bruteforce| = {worst_exact:.3e}")
    print(f"max rel |L_exact - L_cycle_formula| = {worst_cycle:.3e}")
    print(f"instances where L* > pairwise (cycle of length >= 3 is critical): {nonpair}")
    print(f"violations of lower bounds (pairwise, L_coh): {viol_lower}")

    # regular n-gon with identity labels: L* = (2pi - 2pi/n) / (2 sin(pi/n))
    print("\nregular n-gon, identity labels")
    worst_pred, worst_coh, max_pair, worst_pair_even = 0.0, 0.0, 0.0, 0.0
    for n in range(3, 81):
        ang = TWO_PI * np.arange(n) / n
        X = np.c_[np.cos(ang), np.sin(ang)]
        Le, _ = lstar_exact(X, ang)
        pred = (TWO_PI - TWO_PI / n) / (2 * math.sin(math.pi / n))
        Lp = lip_pair_circle(ang, pairwise_dist(X))
        Lc, _ = lcoh(X, ang)
        worst_pred = max(worst_pred, abs(Le - pred) / pred)
        worst_coh = max(worst_coh, abs(Lc - Le) / Le)
        max_pair = max(max_pair, Lp)
        if n % 2 == 0:
            worst_pair_even = max(worst_pair_even, abs(Lp - math.pi / 2))
        if n in (3, 4, 5, 6, 8, 12, 20, 40, 80):
            print(f"n={n:3d}  L*={Le:9.4f}  predicted={pred:9.4f}  pairwise={Lp:.4f}  L_coh={Lc:9.4f}")
    print(f"all n = 3..80: max rel |L* - predicted| = {worst_pred:.3e}, max rel |L_coh - L*| = {worst_coh:.3e}")
    print(f"all n = 3..80: max pairwise = {max_pair:.6f} (pi/2 = {math.pi / 2:.6f}); "
          f"max |pairwise - pi/2| over even n = {worst_pair_even:.3e}")


if __name__ == "__main__":
    main()
