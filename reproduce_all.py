"""Re-run every computation of the paper from scratch and log each stage.

    python reproduce_all.py                  run all stages in order
    python reproduce_all.py --list           list the stages with the paper items they produce
    python reproduce_all.py orbit figures    run only the named stages (in the order given)

Raw outputs go to results/, figures and table rows to outputs/, console output of every command to logs/.
The last stage, check, recomputes every number quoted in the paper from results/ and reports PASS or FAIL.
The script stops at the first command that fails."""
import json
import os
import platform
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(ROOT, "code")
LOGS = os.path.join(ROOT, "logs")

# stage name, paper items, commands; a command is (arguments, file that receives its console output)
STAGES = [
    ("verify", "Table 1 (exact theorems vs brute force)",
     [(["verify_theorems.py", "240"], "results/verify/verify_theorems_log.txt"),
      (["verify2.py"], "results/verify/verify2_log.txt")]),
    ("orbit", "Sec. 7.2, Fig. 1, Table 2 (rotation orbits of an MNIST digit)",
     [(["exp_orbit.py", "4000"], None)]),
    ("scaling", "Sec. 7.2, Fig. 2a (exact L* on GPU up to n = 4096)",
     [(["exp_extra.py", "orbit"], "results/extra/orbit_log.txt")]),
    ("noise", "Sec. 7.3, Fig. 3, Table 3 (label noise on the unit square)",
     [(["exp_noise2d.py"], "results/noise2d/run_log.txt")]),
    ("vortex", "Table 1, Fig. 3a (Monte Carlo test of the vortex law)",
     [(["exp_extra.py", "mc"], None)]),
    ("coil", "Sec. 7.4, Fig. 5, Table 6 (COIL-20; downloads the data if needed)",
     [(["download_coil20.py"], None), (["exp_coil.py", "diag"], None),
      (["exp_coil.py", "nets"], "results/coil/nets_log.txt"), (["exp_coil.py", "joint"], "results/coil/joint_log.txt")]),
    ("cohreg", "Sec. 7.5, Fig. 6, Table 4 (cohomological regularisation)",
     [(["exp_cohreg.py", "8"], "results/cohreg/run_log.txt"), (["exp_cohreg.py", "8", "lift"], None)]),
    ("kclass", "Sec. 7.6 (forced confusion of K-class classifiers)",
     [(["exp_kclass.py"], None)]),
    ("timing", "Sec. 7.7, Table 5 (wall-clock times; machine-dependent)",
     [(["exp_timing.py"], "results/extra/timing2_log.txt")]),
    ("figures", "all figures and table rows in outputs/",
     [(["make_figures.py"], None), (["make_figures2.py"], None), (["fig_fields.py"], None)]),
    ("check", "every number quoted in the paper",
     [(["check_paper_numbers.py"], None)]),
]


def environment():
    info = dict(python=sys.version.split()[0], platform=platform.platform(), processor=platform.processor())
    try:
        import numpy, scipy, matplotlib, torch, torchvision
        info.update(numpy=numpy.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__,
                    torch=torch.__version__, torchvision=torchvision.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception as e:  # report, but do not stop: the first stage will show the real error
        info["import_error"] = repr(e)
    return info


def run(stage, cmds):
    for i, (args, keep) in enumerate(cmds):
        log = os.path.join(LOGS, f"{stage}_{i + 1}_{os.path.splitext(args[0])[0]}.log")
        print(f"[{time.strftime('%H:%M:%S')}] {stage}: python {' '.join(args)}", flush=True)
        t0 = time.time()
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        with open(log, "w", encoding="utf-8") as f:
            p = subprocess.run([sys.executable] + args, cwd=CODE, stdout=f, stderr=subprocess.STDOUT, env=env)
        dt = time.time() - t0
        if keep is not None:
            os.makedirs(os.path.dirname(os.path.join(ROOT, keep)), exist_ok=True)
            with open(log, encoding="utf-8") as src, open(os.path.join(ROOT, keep), "w", encoding="utf-8") as dst:
                dst.write(src.read())
        print(f"           finished in {dt / 60:.1f} min (exit code {p.returncode}); log: {os.path.relpath(log, ROOT)}",
              flush=True)
        if p.returncode != 0:
            with open(log, encoding="utf-8") as f:
                tail = f.read().splitlines()[-25:]
            print("\n".join(tail))
            return p.returncode, dt
    return 0, dt


def main():
    names = [s[0] for s in STAGES]
    if "--list" in sys.argv:
        for name, what, cmds in STAGES:
            print(f"{name:8s} {what}\n         " + "; ".join("python code/" + " ".join(a) for a, _ in cmds))
        return 0
    chosen = sys.argv[1:] or names
    unknown = [c for c in chosen if c not in names]
    if unknown:
        print("unknown stage(s):", ", ".join(unknown), "\navailable:", ", ".join(names))
        return 2
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "environment.json"), "w", encoding="utf-8") as f:
        json.dump(environment(), f, indent=1)
    times = {}
    for name in chosen:
        t0 = time.time()
        code, _ = run(name, dict((s[0], s[2]) for s in STAGES)[name])
        times[name] = round((time.time() - t0) / 60, 2)
        with open(os.path.join(LOGS, "stage_minutes.json"), "w", encoding="utf-8") as f:
            json.dump(times, f, indent=1)
        if code != 0:
            print(f"stage '{name}' failed; see its log in logs/")
            return code
    print("all requested stages finished:", ", ".join(chosen))
    return 0


if __name__ == "__main__":
    sys.exit(main())
