"""Secondary results of the main method (run_main.py, run_llm_main.py) -> figures.

Periodic / conventional missions are those of run.py (same seeds, unchanged schemes).
Writes whatever is complete: python -m gosc_ext.report_second
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .analyze_decouple import holm  # noqa: E402
from .report_main import FIG, J, NAMES, two  # noqa: E402
from .run import HEADLINE, OUT  # noqa: E402

B = 10000


ME = "gosc_goodrate"      # name in the search files; without rescue claims it equals gosc_goodrate_v


def cmp(g, p, metric, target):
    """GOSC mission lists g against baseline p, paired by position (= seed)."""
    r, sg = np.random.default_rng(11), (-1.0 if metric == "completion_time" else 1.0)
    A = lambda d, k: np.array(d[k], float)
    ug, up, yg, yp = A(g, "symbols"), A(p, "symbols"), sg * A(g, metric), sg * A(p, metric)
    i = r.integers(0, len(ug), (B, len(ug)))
    q, d, m = up[i].mean(1) / ug[i].mean(1), (yg - yp)[i].mean(1), (yg - sg * target)[i].mean(1)
    pc = lambda x: np.percentile(x, [2.5, 97.5]).tolist()
    e = dict(ratio=up.mean() / ug.mean(), ci=pc(q), p=min(1, 2 * min((q <= 1).mean(), (q >= 1).mean()) + 1 / B),
             diff=(yg - yp).mean(), dci=pc(d), g=bool(yg.mean() >= sg * target), b=bool(yp.mean() >= sg * target),
             sure=pc(m)[0] > 0, yg=abs(yg.mean()), yp=abs(yp.mean()), ug=ug.mean(), up=up.mean())
    if "total_symbols" in g and "total_symbols" in p and g["total_symbols"][0] is not None:
        e["total"] = np.mean(p["total_symbols"]) / np.mean(g["total_symbols"])
    return e


def merged(name):
    """Search results of run_main.py with the rescue results of run_side_v.py (new claim values).
    Rescue cells never fall back to the old rule: a missing file raises."""
    v = J(f"validate_main_{name}.json")
    n = J(f"validate_side_v_{name}.json")
    assert {k for k in v if k.startswith("rescue")} == set(n), name
    return {**v, **n}


def journal_periodic(st):
    j = J("../results/rev_validation.json")[st]["periodic"]
    e = {"symbols": 1e3 * np.array(j["ksym_per_seed"])}
    e["saved_fraction" if st.startswith("rescue") else "completion_time"] = np.array(j["metric_per_seed"])
    return e


def cell(e):
    if e == "only":
        return "only GOSC"
    mark = ("\\dagger" if not e["g"] else "") + ("\\ddagger" if not e["b"] else "")
    return f"{two(e['ratio'])}\\,{{\\scriptsize[{two(e['ci'][0])}, {two(e['ci'][1])}]}}" + (f"$^{{{mark}}}$" if mark else "")


def overhead(M, base):
    v, old, R = merged("overhead"), J("validate_overhead.json"), {}
    for st in HEADLINE:
        R[st, 0] = base[st]
        for H in (16, 32, 64):
            g, p = v[f"{st}/H{H}"], old[f"{st}/H{H}"].get("periodic")
            R[st, H] = None if not g else "only" if not p else cmp(g, p, g["metric"], g["target"])
    with open(os.path.join(FIG, "table_overhead_main.tex"), "w") as f:
        for st in HEADLINE:
            f.write(NAMES[st] + " & " + " & ".join("--" if R[st, H] is None else cell(R[st, H]) for H in (0, 16, 32, 64)) + "\\\\\n")
    ok = {k: e for k, e in R.items() if isinstance(e, dict)}
    h = holm({k: e["p"] for k, e in ok.items()})
    M["OhCases"], M["OhWins"] = len(R), sum(h[k] < .05 and e["ratio"] > 1 and e["g"] for k, e in ok.items())
    M["OhCheaper"] = sum(h[k] < .05 and e["ratio"] > 1 for k, e in ok.items())
    M["OhLoss"] = sum(h[k] < .05 and e["ratio"] < 1 for k, e in ok.items())
    r = [e["ratio"] for e in ok.values()]
    M["OhLo"], M["OhHi"] = two(min(r)), two(max(r))
    t = {k: e["total"] for k, e in ok.items() if "total" in e}
    M["OhTotLo"], M["OhTotHi"] = two(min(t.values())), two(max(t.values()))
    for k, e in R.items():
        print("overhead", k, e if not isinstance(e, dict) else (two(e["ratio"]), np.round(e["ci"], 2).tolist(), "total", round(e.get("total", np.nan), 2), "meets", e["g"], e["b"], "diff", round(e["diff"], 3), np.round(e["dci"], 3).tolist()))


def noise(M, base):
    v = merged("noise")
    arms = ("exact", "ln1", "quant", "ln2", "perm")
    R = {(st, "exact"): base[st] for st in HEADLINE}
    for st in HEADLINE:
        for a in arms[1:]:
            g = v[f"{st}/{a}"]
            R[st, a] = g and cmp(g, journal_periodic(st), g["metric"], g["target"])
    est = {k: e for k, e in R.items() if k[1] in ("ln1", "quant", "ln2") and e}
    h = holm({k: e["p"] for k, e in est.items()})
    win = [k for k, e in est.items() if h[k] < .05 and e["ratio"] > 1 and e["g"]]
    M["NsCases"], M["NsWins"], M["NsSure"] = 3 * len(HEADLINE), len(win), sum(est[k]["sure"] for k in win)
    M["NsLoss"] = sum(h[k] < .05 and e["ratio"] < 1 for k, e in est.items())
    for t, n in (("search", "S"), ("rescue", "R")):
        r = [R[st, "perm"]["ratio"] for st in HEADLINE if st.startswith(t) and R[st, "perm"]]
        M[f"NsPerm{n}Lo"], M[f"NsPerm{n}Hi"] = (two(min(r)), two(max(r))) if r else ("--", "--")
    for k, e in R.items():
        print("noise", k, e and (two(e["ratio"]), np.round(e["ci"], 2).tolist(), "meets", e["g"], "sure", e["sure"], "Holm", round(h.get(k, -1), 4)))
    plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.45, 2.15))
    for st, c, m in zip(HEADLINE, ("#2a78d6", "#1baf7a", "#eda100", "#e34948", "#4a3aa7", "#eb6834"), "osD^vP"):
        y = [R[st, a]["ratio"] if R[st, a] else np.nan for a in arms]
        ax.plot(range(5), y, color=c, lw=1, marker=m, ms=4, label=NAMES[st].replace("{=}", "=").replace("$-5$\\,dB", "$-5$ dB"))
        for x, a in enumerate(arms):
            if R[st, a] and not R[st, a]["g"]:
                ax.plot([x], [y[x]], marker=m, ms=4, color=c, mfc="white", zorder=4)
    ax.axhline(1, color="#7a7974", ls="--", lw=.8)
    ax.set_yscale("log")
    ax.set_xticks(range(5))
    ax.set_xticklabels(["exact", "$\\sigma=1$", "power\nof ten", "$\\sigma=2$", "content-\nindependent"], fontsize=6.8)
    ax.set_ylabel("Periodic / GOSC", fontsize=7.5)
    ax.tick_params(axis="y", labelsize=7)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=6.3, ncol=3, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, .89))
    fig.savefig(os.path.join(FIG, "fig_noise_main.pdf"))
    fig.savefig(os.path.join(FIG, "fig_noise_main.png"), dpi=160)
    plt.close(fig)


def shared(M):
    v, old = merged("shared"), J("validate_shared.json")
    for st, o in old.items():
        g, p = v[f"{st}/-"], o.get("periodic")
        if not g or not p:
            print("shared", st, "GOSC reached:", bool(g), "periodic reached:", bool(p))
            continue
        # scheduling requests / buffer reports count as uplink channel uses (1 bit each)
        g, p = ({**x, "symbols": (np.array(x["symbols"], float) + np.array(x["ul_ctrl_symbols"], float)).tolist()} for x in (g, p))
        e = cmp(g, p, o["metric"], o["target"])
        tag = "Sh" + {"search-B600": "SixH", "search-B300": "ThreeH", "search-B150": "OneF", "rescue-B300": "Rescue"}[st]
        M[tag] = f"{two(e['ratio'])} [{two(e['ci'][0])}, {two(e['ci'][1])}]"
        print("shared", st, M[tag], "meets", e["g"], e["b"], "outcome", round(e["yg"], 3), round(e["yp"], 3))


def robust(M):
    D = {}
    for r in map(json.loads, open(os.path.join(OUT, "main_robust.jsonl"))):
        D.setdefault((r["setting"], r["scheme"]), {})[r["seed"]] = r
    L = lambda k: {q: [D[k][s][q] for s in range(100)] for q in ("symbols", "completion_time")}
    f = lambda e: f"{-e['diff']:.1f} [{-e['dci'][1]:.1f}, {-e['dci'][0]:.1f}]".replace("[-", "[$-$").replace(", -", ", $-$").replace("-0.0", "0.0")
    for st in dict.fromkeys(k[0] for k in D):
        e = cmp(L((st, ME)), L((st, "sem")), "completion_time", 1e9)
        print(f"robust {st:8s} GOSC {e['yg']:.1f} slots {e['ug'] / 1e3:.1f}k | sem {e['yp']:.1f} {e['up'] / 1e3:.1f}k | ratio {e['ratio']:.2f} | GOSC faster by {e['diff']:.1f} [{e['dci'][0]:.1f}, {e['dci'][1]:.1f}]")
    e = {s: cmp(L(("snr5", ME)), L(("snr5", s)), "completion_time", 1e9) for s in ("sem", "raw", "nl")}
    M["DefT"], M["DefU"] = f"{e['sem']['yg']:.1f}", f"{e['sem']['ug'] / 1e3:.1f}"
    for s, n in (("sem", "Sem"), ("raw", "Raw"), ("nl", "Nl")):
        x = e[s]
        M[f"Def{n}D"] = f"{x['diff']:.1f} [{x['dci'][0]:.1f}, {x['dci'][1]:.1f}]".replace("[-", "[$-$")
        if x["diff"] < 0:
            M[f"Def{n}D"] = "$-$" + M[f"Def{n}D"][1:]
        M[f"Def{n}U"] = f"{x['up'] / 1e3:.1f}"


def llm(M):
    old = {}
    for p in ("../results/llm_mixed.jsonl", "llm_r2.jsonl"):
        for r in map(json.loads, open(os.path.join(OUT, p))):
            old.setdefault((r["team"], r["scheme"], r["seed"]), r)
    new = {(r["team"], r["seed"]): r for r in map(json.loads, open(os.path.join(OUT, "llm_main.jsonl")))}
    rb = {r["seed"]: r for r in map(json.loads, open(os.path.join(OUT, "main_robust.jsonl"))) if r["setting"] == "snr5" and r["scheme"] == ME}
    lines, ratios, ag = [], [], []
    for team, nm in (("planner", "Planner only"), ("mixed", "Qwen2.5-3B"), ("mixed_llama", "Llama-3.2-3B")):
        seeds = [s for s in range(50) if (s in rb if team == "planner" else (team, s) in new)]
        if len(seeds) < 50:
            print("llm", team, "only", len(seeds), "missions; not reported")
            continue
        G = [rb[s] if team == "planner" else new[team, s] for s in seeds]
        S = [old[team, "sem", s] for s in seeds]
        l = lambda x: {q: [r[q] for r in x] for q in ("symbols", "completion_time")}
        e = cmp(l(G), l(S), "completion_time", 1e9)
        d = f"{e['diff']:.1f} [{e['dci'][0]:.1f}, {e['dci'][1]:.1f}]".replace("[-", "[$-$").replace("$-$", "$-$")
        d = ("$-$" + d[1:]) if d[0] == "-" else d
        lines += [f"{nm} & Every slot & {e['yp']:.1f} & {e['up'] / 1e3:.1f} & \\multirow{{2}}{{*}}{{{d}}} & \\multirow{{2}}{{*}}{{{e['ratio']:.2f} [{e['ci'][0]:.2f}, {e['ci'][1]:.2f}]}}\\\\",
                  f" & \\textbf{{GOSC}} & {e['yg']:.1f} & {e['ug'] / 1e3:.1f} & & \\\\", "\\midrule"]
        if team != "planner":
            ratios.append(e["ratio"])
            x = G + S
            ag.append(100 * sum(r["llm_agree"] for r in x) / sum(r["llm_decisions"] for r in x))
            assert all(r["llm_fallbacks"] == 0 for r in x)
        M["LmD" + {"planner": "Plan", "mixed": "Qwen", "mixed_llama": "Llama"}[team]] = d
        print("llm", team, e["yg"], e["yp"], e["ratio"], e["diff"], e["dci"])
    with open(os.path.join(FIG, "table_llm_main.tex"), "w") as f:
        f.write("\n".join(lines[:-1]) + "\n")
    if len(ratios) == 2:
        M["LmLo"], M["LmHi"] = f"{min(ratios):.1f}", f"{max(ratios):.1f}"
        M["LmAgLo"], M["LmAgHi"] = f"{min(ag):.0f}", f"{max(ag):.0f}"


def main():
    M, v = {}, J("validate_decouple.json")
    x = J("validate_side_v_exact.json")
    v.update({st: {**v[st], ME: x[st]} for st in x})
    base = {st: cmp(v[st][ME], journal_periodic(st), v[st]["metric"], v[st]["target"]) for st in HEADLINE}
    for name, f, a in (("validate_side_v_overhead.json", overhead, (M, base)), ("validate_side_v_noise.json", noise, (M, base)),
                       ("validate_side_v_shared.json", shared, (M,)), ("main_robust.jsonl", robust, (M,)), ("llm_main.jsonl", llm, (M,))):
        if os.path.exists(os.path.join(OUT, name)):
            f(*a)
        else:
            print("pending:", name)
    with open(os.path.join(FIG, "numbers_second.tex"), "w") as f:
        for k, x in M.items():
            f.write(f"\\newcommand{{\\{k}}}{{{x}}}\n")
    print(M)


if __name__ == "__main__":
    main()
