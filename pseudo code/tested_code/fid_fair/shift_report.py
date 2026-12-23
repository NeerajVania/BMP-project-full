r"""How far does each edit move the grade? The yardstick for every grade-shift plan (runs in seconds, no GPU).

    python fid_fair/shift_report.py v3                 # one scored set
    python fid_fair/shift_report.py pair v3            # new set against a baseline: differences with 95 % intervals + gates

Needs out/bench/scores/<name>_edits.csv, written by  python fid_fair/score_bench.py --set <name>=<latents.pt> --decoder ...

share(s -> t) = (mean E of the edits s -> t  -  real mean E of grade s) / (real mean E of grade t - real mean E of grade s)
    1.0 = the edited eyes look, on average, as severe to the grader as real eyes of the target grade
    0.0 = nothing happened;  above 1.2 = exaggerated.  E = expected grade of the plain Berens ResNet-50 (the judge).
    Real DR2 eyes sent through our VAE only reach 0.87 of DR0 -> DR2, so 0.85 is as good as it can get there.
"""
import json
import warnings
import sys

import numpy as np
import pandas as pd

FAIL = [(0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]      # the edits that fail today: ADDING mild / moderate disease
S = "out/bench/scores"
warnings.filterwarnings("ignore", message="All-NaN slice")


def load(name):
    d = pd.read_csv(f"{S}/{name}_edits.csv")
    return d, np.array(json.load(open(f"{S}/{name}.json"))["real_E"])


def cube(d, col="E"):
    """eyes x targets matrix per source grade: {s: (names, array (n_eyes, 5))}"""
    return {s: (lambda p: (list(p.index), p.values))(g.pivot(index="image_name", columns="target", values=col)) for s, g in d.groupby("source")}


def shares(c, real, pick=None):
    m = np.full((5, 5), np.nan)
    for s, (_, a) in c.items():
        x = (a if pick is None else a[pick[s]]).mean(0)
        for t in range(5):
            if t != s:
                m[s, t] = (x[t] - real[s]) / (real[t] - real[s])
    return m


def main(names):
    np.set_printoptions(precision=2, suppress=True, linewidth=140)
    d, real = load(names[0])
    c = cube(d)
    m = shares(c, real)
    print(f"{names[0]}: real mean E per grade {real}")
    print("mean E (plain grader), rows = source grade, columns = target grade\n", np.stack([c[s][1].mean(0) for s in sorted(c)]))
    print("share of the real grade gap covered\n", m)
    print("robust grader, mean E\n", np.stack([v[1].mean(0) for _, v in sorted(cube(d, "E_robust").items())]))
    fail = np.mean([m[p] for p in FAIL])
    print(f"mean share of the {len(FAIL)} failing pairs {fail:.3f} | exact hits on changed grades "
          f"{(d.pred == d.target)[d.source != d.target].mean():.3f} | PSNR of upward edits {d[d.target > d.source].psnr.mean():.2f} dB")
    if len(names) < 2:
        return
    b, _ = load(names[1])
    cb = cube(b)
    for s in c:                                         # same eyes, same order
        assert c[s][0] == cb[s][0], "the two sets must hold the same eyes"
    mb, rng, boot = shares(cb, real), np.random.default_rng(0), []
    for _ in range(1000):
        pick = {s: rng.integers(0, len(c[s][0]), len(c[s][0])) for s in c}
        boot.append(shares(c, real, pick) - shares(cb, real, pick))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    print(f"\n{names[0]} - {names[1]}, share per pair [95 % interval over eyes]")
    for s in range(5):
        for t in range(5):
            if s != t:
                print(f"  DR{s}->DR{t}  {mb[s, t]:+.2f} -> {m[s, t]:+.2f}   {m[s, t] - mb[s, t]:+.2f} [{lo[s, t]:+.2f}, {hi[s, t]:+.2f}]" + ("   <- failing pair" if (s, t) in FAIL else ""))
    diff = np.array([np.mean([q[p] for p in FAIL]) for q in boot])
    j, k = (json.load(open(f"{S}/{n}.json")) for n in names[:2])
    ok = lambda x: "PASS" if x else "FAIL"
    print(f"\nGATES\n  mean share of the failing pairs >= 0.70 : {fail:.2f} ({ok(fail >= .70)}); change {fail - np.mean([mb[p] for p in FAIL]):+.2f} [{np.percentile(diff, 2.5):+.2f}, {np.percentile(diff, 97.5):+.2f}]")
    print(f"  DR0->DR2 share >= 0.60                  : {m[0, 2]:.2f} ({ok(m[0, 2] >= .60)})")
    up = {(s, t): m[s, t] for s in range(5) for t in range(s + 1, 5)}
    worst = max(up, key=up.get)
    print(f"  no upward pair above 1.35               : DR{worst[0]}->DR{worst[1]} {up[worst]:.2f} ({ok(up[worst] <= 1.35)})")
    print(f"  FID (5000 edits) at most +0.6 worse     : {k['FID']:.2f} -> {j['FID']:.2f} ({ok(j['FID'] <= k['FID'] + .6)})")
    for t in (2, 3):
        print(f"  KID_acq target DR{t} at most +0.3 worse   : {k['KID_acq_t'][t]:.2f} -> {j['KID_acq_t'][t]:.2f} ({ok(j['KID_acq_t'][t] <= k['KID_acq_t'][t] + .3)})")
    print(f"  same-grade edits keep the eye (PSNR)    : {k['PSNR_same']:.2f} -> {j['PSNR_same']:.2f} dB ({ok(j['PSNR_same'] >= k['PSNR_same'] - .5)})")
    print(f"  blur gradient not worse than -0.05 more : {k['blur_gradient']:+.3f} -> {j['blur_gradient']:+.3f} ({ok(j['blur_gradient'] >= k['blur_gradient'] - .05)})")
    print("  and the robust grader and the RETFound probe must move the same way (check by eye above / probe_bench.py)")


if __name__ == "__main__":
    main(sys.argv[1:] or ["v3"])
