"""Numbers of the scheduler comparisons -> figures/numbers_r3.tex (never typed by hand).

    python -m gosc_ext.report_r3
"""
import json
import os

import numpy as np

from .analyze_decouple import holm
from .run import HEADLINE, OUT

FIG = os.path.join(OUT, "..", "figures")
os.makedirs(FIG, exist_ok=True)


NAMES = {"search-W100": "Search, $W{=}100$", "search-K10": "Search, $K{=}10$", "search-clustered": "Search, clustered",
         "rescue-W100": "Rescue, $W{=}100$", "rescue-W50": "Rescue, $W{=}50$", "rescue-snr-5": "Rescue, $-5$\\,dB"}
COMP = ("gosc_convrate", "gosc_goodrate", "periodic_uep", "aoi_uep")


def num(x):
    return f"{x:.1f}" if x >= 10 else f"{x:.2f}"


def joint_table():
    """Frontier cost ratios comparator/GOSC (evaluation seeds); bold: significant after Holm."""
    d = json.load(open(os.path.join(OUT, "decouple_summary.json")))
    with open(os.path.join(FIG, "table_joint.tex"), "w") as f:
        for st in HEADLINE:
            c = []
            for s in COMP:
                e = d[st][s]
                if e["ratio_ci"] is None:
                    c.append("not reached" if not np.isfinite(e["ratio"]) else num(e["ratio"]))
                    continue
                t = f"{num(e['ratio'])} [{num(e['ratio_ci'][0])}, {num(e['ratio_ci'][1])}]"
                c.append(f"\\textbf{{{t}}}" if e["p_holm"] < 0.05 else t)
            f.write(f"{NAMES[st]} & " + " & ".join(c) + "\\\\\n")


def fresh_table(name, tag):
    """Frozen points on fresh seeds: ratio of channel uses to GOSC, outcome difference, targets."""
    path = os.path.join(OUT, name)
    if not os.path.exists(path):
        return {}
    d, rng, ps, out = json.load(open(path)), np.random.default_rng(3), {}, {}
    if name == "validate_nr.json":                    # rescue: new claim values (run_side_v.py)
        n = json.load(open(os.path.join(OUT, "validate_side_v_nr.json")))
        for k in d:
            if k.startswith("rescue"):
                d[k]["gosc"] = n[f"{k}/-"]
    for st, e in d.items():
        sg = -1.0 if e["metric"] == "completion_time" else 1.0
        for k in e:
            if k in ("metric", "target", "gosc") or not e[k] or not e["gosc"]:
                continue
            a, b = e["gosc"], e[k]
            ca, cb = np.array(a["symbols"], float), np.array(b["symbols"], float)
            ya, yb = sg * np.array(a[e["metric"]], float), sg * np.array(b[e["metric"]], float)
            i = rng.integers(0, len(ca), (10000, len(ca)))
            q, df = cb[i].mean(1) / ca[i].mean(1), (ya - yb)[i].mean(1)
            ps[st, k] = 2 * min((q <= 1).mean(), (q >= 1).mean()) + 1e-4
            ma, mb = ya - sg * e["target"], yb - sg * e["target"]
            out[st, k] = dict(points=(a["point"], b.get("scheme"), b["point"]), n=len(ca), ratio=cb.mean() / ca.mean(),
                              ci=np.percentile(q, [2.5, 97.5]).tolist(), diff=(ya - yb).mean(),
                              dci=np.percentile(df, [2.5, 97.5]).tolist(), y=(abs(ya.mean()), abs(yb.mean())),
                              cost=(ca.mean(), cb.mean()), meets=(bool(ma.mean() >= 0), bool(mb.mean() >= 0)),
                              sure=tuple(bool(np.percentile(m[i].mean(1), 2.5) > 0) for m in (ma, mb)))
    h, M = holm(ps), {}
    for (st, k), o in out.items():
        o["p_holm"] = h[st, k]
        print(tag, st, k, {a: (np.round(b, 3).tolist() if a not in ("points", "meets", "sure") else b) for a, b in o.items()})
        key = tag + "".join(w.capitalize() for w in st.replace("100", "H").replace("50", "F").replace("10", "T").replace("-5", "-low").split("-"))
        M[key + {"gosc_goodrate": "Good", "periodic": "Per"}[k]] = f"{num(o['ratio'])} [{num(o['ci'][0])}, {num(o['ci'][1])}]"
    json.dump({f"{a}/{b}": o for (a, b), o in out.items()}, open(os.path.join(OUT, name.replace(".json", "_summary.json")), "w"), indent=1, default=float)
    return M


def main():
    M = {}
    e = json.load(open(os.path.join(OUT, "exactness_v_good.json")))
    n = int(sum(c["instances"] for c in e.values()))
    M["ExN"] = f"{n:,}".replace(",", "{,}")

    def rng(k, d=1):
        v = [100 * c[k] for c in e.values()]
        return f"{min(v):.{d}f}--{max(v):.{d}f}"
    M["ExSlack"], M["ExFull"], M["ExNoFill"] = rng("slack"), rng("exact_full"), rng("exact_x")
    M["ExBindFull"], M["ExBindNoFill"] = rng("bind_exact_full", 0), rng("bind_exact_x", 0)
    M["ExGap"] = f"{100 * max(c['gap_full'] for c in e.values()):.2f}"

    M["ZeroV"], M["WithinE"] = rng("zero_value", 0), rng("within_e", 0)
    cal = json.load(open(os.path.join(OUT, "delay_choice.json")))["score"]
    for k, sch in zip("ABCD", ("gosc_b0.5", "gosc_b0.9", "gosc_b0.99", "gosc_goodrate")):
        M["Cal" + k] = f"{cal[sch]:.2f}"

    v = json.load(open(os.path.join(OUT, "validate_noise.json")))
    j = json.load(open(os.path.join(OUT, "..", "results", "rev_validation.json")))
    r, ps, mean_ok, ci_ok, above = np.random.default_rng(0), {}, {}, {}, {}
    for st in HEADLINE:
        per = np.array(j[st]["periodic"]["ksym_per_seed"], float)
        for arm in ("ln0.5", "ln1", "ln2", "quant"):
            a, k = v[f"{st}/{arm}"], (st, arm)
            g = np.array(a["symbols"], float) / 1e3
            m = (np.array(a[a["metric"]], float) - a["target"]) * (-1 if a["metric"] == "completion_time" else 1)
            i = r.integers(0, 100, (10000, 100))
            q = per[i].mean(1) / g[i].mean(1)
            ps[k] = 2 * min((q <= 1).mean(), (q >= 1).mean()) + 1e-4
            above[k], mean_ok[k] = per.mean() > g.mean(), m.mean() >= 0
            ci_ok[k] = np.percentile(m[i].mean(1), 2.5) > 0
    h = holm(ps)
    win = [k for k in ps if above[k] and h[k] < 0.05 and mean_ok[k]]
    M["NoiseWins"], M["NoiseCases"], M["NoiseStrict"] = len(win), len(ps), sum(ci_ok[k] for k in win)
    joint_table()
    M.update(fresh_table("confirm_r3.json", "Conf"))
    M.update(fresh_table("validate_nr.json", "Nr"))
    with open(os.path.join(FIG, "numbers_r3.tex"), "w") as f:
        for k, x in M.items():
            f.write(f"\\newcommand{{\\{k}}}{{{x}}}\n")
    print(M)


if __name__ == "__main__":
    main()
