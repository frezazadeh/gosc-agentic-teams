"""Fourth final comparison: GOSC with value-priced confirmations (confirm.py) against ALL FIVE MAPPO runs.

Fixed on 27 Dec 2026 before any run below; developed on seeds 20000000-20000059 only.  Known when this was
written: in the third comparison one of five MAPPO runs (s3) was 5% cheaper than GOSC in two rescue settings, one
tied at K = 10, and GOSC missed the clustered search target.  The paper must say that this is the fourth.

  method    gosc_w0.03 in every setting.  w = 0.01 was cheaper on the development seeds, but left 1.9 (rescue) and 3.0
            (-5 dB) of 8 reports to the end of the mission; w = 0.03 leaves 0.7 and 1.4.
  rivals    learned_s0..4 as trained.  learnedc_s0..4 (rescue only): the same policies with GOSC's confirmation
            rule and accounting, kappa = w / eta of GOSC's frozen point: a control for where a gain comes from.
            All other schemes keep the points frozen in s_frozen.json.
  tune      seeds 20001000-20001199.  GOSC and every learned policy get five prices, step 1.18-1.39 around the
            point of the third comparison, and then the same rule: while no price qualifies, add the next lower
            one (at most 4); while the highest price qualifies, add the next higher one (at most 4).
            A price qualifies if the mean outcome meets the target by one standard error (the third comparison
            had no margin and one of its points missed).  Frozen: the cheapest qualifying price.
  final     seeds 21000000-21000399, every frozen point once.  Verdicts of analyze_delay.py, Holm over all ratios.
            Reported whatever the outcome; no further change of GOSC after reading it.

    python -m gosc_ext.run_c tune|control|final|report [--workers 5]
"""
import argparse
import collections
import json
import os
from multiprocessing import Pool

import numpy as np

from . import adaptive, confirm, decouple, delay, learned, run_v, sota  # noqa: F401
from . import run_s  # noqa: F401  (registers the SchedNet runs)
from . import schemes as _S
from .run import HEADLINE, OUT, SETTINGS
from .sim import ExtSimulation
from .validate import meets, point_kw, reference

ME = "gosc_w0.03"
TUNE, FINAL = range(20_001_000, 20_001_200), range(21_000_000, 21_000_400)
P = lambda n: os.path.join(OUT, f"c_{n}")
START = {"search-W100": 5.5e-6, "search-K10": 7.5e-5, "search-clustered": 2.2e-5, "rescue-W100": 0.01, "rescue-W50": 0.01, "rescue-snr-5": 0.0035}
STEP = 1.3
RIVALS = ("periodic", "whittle", "aoii", "tom2c", "schednet")
metric = lambda st: "saved_fraction" if st.startswith("rescue") else "completion_time"


def ladder(st, s, i):
    """Price number i (0: start) of a scheme's ladder; the learned policies start at their previous point."""
    if s == ME:
        return START[st] * STEP ** i
    r = s[-2:]
    F, G = (json.load(open(os.path.join(OUT, f))) for f in ("s_frozen.json", "s_runs_frozen.json"))
    p = G.get(f"{st}/learned_{r}") or F[f"{st}/learned"][1]
    return float(p[3:]) * 1.18 ** i


def register(s):
    """learnedc_<kappa>_s<run>, also inside worker processes."""
    if s.startswith("learnedc_") and s not in _S.EXT_SCHEMES:
        k, r = float(s.split("_")[1]), int(s[-1])
        _S.EXT_SCHEMES[s] = lambda c, ch: confirm.ConfirmLearned(c, ch, os.path.join(learned.ROOT, f"{c.task}_s{r}_best.npz"), k)
    return s


def job(a):
    st, s, p, seed = a
    register(s)
    sim = ExtSimulation(SETTINGS[st].with_(**point_kw(p)), s, seed)
    o = sim.run()
    return dict(setting=st, scheme=s, point=p, seed=seed, symbols=o["symbols"], **{metric(st): o[metric(st)]}, completion=o["completion_time"],
                n_open=getattr(sim, "n_open", 0), settled=getattr(sim, "settled", 0))


def rd(n):
    out = []
    if os.path.exists(P(n)):
        for x in open(P(n)):
            try:
                out.append(json.loads(x))
            except ValueError:
                pass                                          # a line cut by an interruption: run again
    return out


def run(pool, jobs, name):
    seen = {(r["setting"], r["scheme"], r["point"], r["seed"]) for r in rd(name)}
    jobs = [j for j in dict.fromkeys(jobs) if j not in seen]
    print(name, len(jobs), "missions", flush=True)
    with open(P(name), "a") as f:
        f.write("\n" if seen else "")
        for i, r in enumerate(pool.imap_unordered(job, jobs, chunksize=2), 1):
            f.write(json.dumps(r) + "\n")
            if i % 200 == 0:
                f.flush()
            if i % 2000 == 0:
                print("  ", i, flush=True)


def tune(pool, schemes, name, frozen):
    cells = {(st, s): list(range(-2, 3)) for st, s in schemes}
    tag = lambda st, s, i: f"eta{ladder(st, s, i):.4g}"
    for _ in range(9):
        run(pool, [(st, s, tag(st, s, i), q) for q in TUNE for (st, s), I in cells.items() for i in I], name)
        D = collections.defaultdict(list)
        for r in rd(name):
            D[r["setting"], r["scheme"], r["point"]].append((r["symbols"], r[metric(r["setting"])]))
        more, F = 0, {}
        for (st, s), I in cells.items():
            m, target = reference(st)
            ok = {}
            for i in I:
                a = np.array(D[st, s, tag(st, s, i)], float)
                assert len(a) == len(TUNE)
                se = a[:, 1].std(ddof=1) / len(a) ** .5
                if meets(m, a[:, 1].mean() + (se if m == "completion_time" else -se), target):
                    ok[i] = a[:, 0].mean()
            if not ok and min(I) > -6:
                I.insert(0, min(I) - 1)
                more += 1
            elif max(I) in ok and max(I) < 6:
                I.append(max(I) + 1)
                more += 1
            if ok:
                i = min(ok, key=ok.get)
                F[f"{st}/{s}"] = (s, tag(st, s, i), float(ok[i]))
        if not more:
            break
    for st, s in cells:
        print("frozen", st, s, F.get(f"{st}/{s}", "target not reached"), flush=True)
    json.dump(F, open(P(frozen), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("tune", "control", "final", "report"))
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    if a.phase == "report":
        return report()
    with Pool(a.workers) as pool:
        if a.phase == "tune":
            tune(pool, [(st, s) for st in HEADLINE for s in (ME, *(f"learned_s{k}" for k in range(5)))], "tune.jsonl", "frozen.json")
        elif a.phase == "control":
            tune(pool, control(), "control.jsonl", "frozen_control.json")
        else:
            F = {**json.load(open(P("frozen.json"))), **json.load(open(P("frozen_control.json")))}
            pts = [(k.split("/")[0], v[0], v[1]) for k, v in F.items()]
            for k, v in json.load(open(os.path.join(OUT, "s_frozen.json"))).items():
                if k.split("/")[1] in RIVALS:
                    pts.append((k.split("/")[0], v[0], v[1]))
            run(pool, [(*p, q) for q in FINAL for p in pts], "final.jsonl")
            report()


def control():
    """The five policies with GOSC's confirmation rule, at the kappa of GOSC's frozen point."""
    F, out = json.load(open(P("frozen.json"))), []
    for st in HEADLINE:
        if st.startswith("rescue"):
            kappa = 0.03 / float(F[f"{st}/{ME}"][1][3:])
            for r in range(5):
                out.append((st, f"learnedc_{kappa:.3g}_s{r}"))
    return out


def report():
    from .analyze_decouple import holm
    from .report_second import cmp
    D, res = collections.defaultdict(dict), {}
    for r in rd("final.jsonl"):
        D[r["setting"], r["scheme"]][r["seed"]] = r
    for (st, s), v in sorted(D.items()):
        if s == ME:
            continue
        m, target = reference(st)
        assert len(v) == len(D[st, ME]) == len(FINAL), (st, s, len(v))
        col = lambda f: {q: [D[st, f][i][q] for i in FINAL] for q in ("symbols", m)}
        res[f"{st}/{s}"] = dict(cmp(col(ME), col(s), m, 0.0), target=target, metric=m, point=v[FINAL[0]]["point"], me_point=D[st, ME][FINAL[0]]["point"],
                                open_gosc=float(np.mean([r["n_open"] for r in D[st, ME].values()])), settled_gosc=float(np.mean([r["settled"] for r in D[st, ME].values()])))
    h, tot = holm({k: e["p"] for k, e in res.items()}), collections.Counter()
    for k, e in res.items():
        lo, hi = e["dci"]
        g, l = bool(meets(e["metric"], e["yg"], e["target"])), bool(meets(e["metric"], e["yp"], e["target"]))
        v = "tie" if h[k] >= .05 else ("win" if hi >= 0 and g else "mixed") if e["ratio"] > 1 else ("loss" if lo <= 0 and l else "mixed")
        e.update(p_holm=h[k], verdict=v, gosc_meets=g, rival_meets=l)
        fam = "MAPPO+rule" if "learnedc" in k else "MAPPO" if "learned" in k else "other"
        tot[fam, v] += 1
        print(f"{k:38s} {e['point']:14s} GOSC {e['yg']:.3f} ({e['ug']:.0f}) {g} rival {e['yp']:.3f} ({e['up']:.0f}) {l} ratio {e['ratio']:.2f} [{e['ci'][0]:.2f}, {e['ci'][1]:.2f}] diff {e['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}] {v}")
    print({"/".join(k): n for k, n in sorted(tot.items())})
    json.dump(res, open(P("summary.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
