"""Main table, frontier figure and macros of the fourth comparison (run_c.py, run_c_extra.py, run_c_transfer.py, run_c_side.py)
-> figures/{table_final_c,numbers_c}.tex, fig_frontiers_c.pdf.  Every number of the text comes from here.

    python -m gosc_ext.report_c
"""
import collections
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import run_s as R  # noqa: E402
from .report_objective_ranks import main as rank_report  # noqa: E402
from .report_main import FIG, NAMES, two  # noqa: E402
from .run import HEADLINE, OUT  # noqa: E402
from .validate import reference  # noqa: E402

J = lambda n: json.load(open(os.path.join(OUT, n)))
rd = lambda n: [json.loads(x) for x in open(os.path.join(OUT, n)) if x.strip()]
SET = dict(zip(HEADLINE, "SKCRWN"))
EXT = (("sem_", "Per"), ("whittle", "Whi"), ("aoii", "Aoi"), ("tom2c", "Tom"), ("schednet", "Sch"))
OWN = (("c_per", "PerG"), ("c_age", "AoiG"), ("c_conv", "Conv"), ("c_joint", "Jnt"))
V = lambda E, x: sum(e["verdict"] == x for e in E)
sig = lambda e: e["ratio"] > 1 and e["p_holm"] < .05


def mark(e):
    better = e["dci"][1] < 0 if e["metric"] == "saved_fraction" else e["dci"][1] < 0
    worse = e["dci"][0] > 0
    m = ("\\star" if better else "\\circ" if worse else "") + ("" if e["rival_meets"] else "\\ddagger") + ("=" if e["p_holm"] >= .05 else "")
    return f"$^{{{m}}}$" if m else ""


def main():
    M, S, W = {}, J("c_summary_all.json"), J("c_vsummary.json")
    assert len(S) == 73 and len(W) == 31
    runs = {k: e for k, e in S.items() if "/learned_s" in k}
    ctl = {k: e for k, e in S.items() if "/learnedc_" in k}
    ext = {k: e for k, e in S.items() if k not in runs and k not in ctl}
    half, G = [], {}
    with open(os.path.join(FIG, "table_final_c.tex"), "w") as f:
        for st in HEADLINE:
            k = 100 if st.startswith("rescue") else 1
            E = {q.split("/")[1]: e for q, e in S.items() if q.startswith(st + "/")}
            g = next(iter(E.values()))
            G[st] = g
            c = [f"{k * g['target']:.1f}", f"{k * g['yg']:.1f}" + ("" if g["gosc_meets"] else "$^\\ddagger$"), f"{g['ug'] / 1e3:.2f}"]

            def cell(e):
                if e is None:
                    return "n.r."
                half.append((e["ci"][1] - e["ci"][0]) / 2 / e["ratio"])
                t = two(e["ratio"]) + mark(e)
                return f"\\textbf{{{t}}}" if e["verdict"] == "win" else t
            one = lambda D, p: next((e for s, e in D.items() if s.startswith(p)), None)
            c += [cell(one(E, p)) for p, _ in EXT] + [cell(E[f"learned_s{r}"]) for r in range(5)]
            Wst = {q.split("/")[1]: e for q, e in W.items() if q.startswith(st + "/")}
            c += [cell(one(Wst, p)) for p, _ in OWN]
            for D, L in ((E, EXT), (Wst, OWN)):
                for p, n in L:
                    e = one(D, p)
                    if e:
                        M[n + SET[st]] = two(e["ratio"])
            r = [E[f"learned_s{i}"]["ratio"] for i in range(5)]
            M["LrnLo" + SET[st]], M["LrnHi" + SET[st]] = two(min(r)), two(max(r))
            f.write(" & ".join([NAMES[st]] + c) + "\\\\\n" + ("\\midrule\n" if st == "search-clustered" else ""))
    M["FinHalf"] = f"{100 * max(half):.0f}"
    for n, D in (("Ext", ext), ("Run", runs), ("Ctl", ctl)):
        E = list(D.values())
        M.update({n + "Cells": len(E), n + "Win": V(E, "win"), n + "Tie": V(E, "tie"), n + "Mix": V(E, "mixed"), n + "Loss": V(E, "loss"), n + "Sig": sum(map(sig, E))})
        M[n + "Lo"], M[n + "Hi"] = two(min(e["ratio"] for e in E)), two(max(e["ratio"] for e in E))
    for p, n in EXT:
        r = [e["ratio"] for q, e in ext.items() if q.split("/")[1].startswith(p)]
        M[f"Fin{n}Lo"], M[f"Fin{n}Hi"] = two(min(r)), two(max(r))
    M["RunSaveLo"], M["RunSaveHi"] = (f"{100 * (1 - 1 / f(e['ratio'] for e in runs.values())):.0f}" for f in (min, max))
    q = []
    for st in HEADLINE:
        if G[st]["gosc_meets"]:
            q.append(100 * (1 - G[st]["ug"] / min(e["up"] for k, e in {**ext, **runs}.items() if k.startswith(st + "/") and e["rival_meets"])))
    M["SaveLo"], M["SaveHi"] = f"{min(q):.0f}", f"{max(q):.0f}"
    sure = established()                                     # not the field "sure" of the summary, which is about something else
    M["FinMeet"], M["FinSure"] = sum(g["gosc_meets"] for g in G.values()), len(sure)
    n5 = G["rescue-snr-5"]
    M["MissOut"], M["MissTar"] = f"{100 * n5['yg']:.1f}", f"{100 * n5['target']:.1f}"
    M["OpenR"], M["OpenN"], M["SettleN"], M["SettleR"] = f"{G['rescue-W100']['open_gosc']:.2f}", f"{n5['open_gosc']:.2f}", f"{n5['settled_gosc']:.0f}", f"{G['rescue-W100']['settled_gosc']:.0f}"
    M["MissGap"] = f"{100 * (n5['target'] - n5['yg']):.1f}"
    M["FinSureW"] = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}[M["FinSure"]]
    M["LrnFiveK"] = two(S["search-K10/learned_s4"]["ratio"])
    print("established:", sure, "ties:", [k for k, e in S.items() if e["verdict"] == "tie"])
    # Sensitivity to w and confirmations at once
    for s, n in (("gosc_w0.01", "Wlow"), ("gosc_w0.1", "Whigh"), ("gosc_wnow", "Now")):
        for st in HEADLINE[3:]:
            M[n + SET[st]] = two(W[f"{st}/{s}"]["ratio"])
    # Unseen conditions
    T = J("c_transfer_summary.json")
    tr = lambda t, p: {k: e for k, e in T.items() if k.startswith(t) and k.split("/")[2].startswith(p)}
    A = list(tr("", "learned_s").values())
    M.update(TrCells=len(A), TrWin=V(A, "win"), TrTie=V(A, "tie"), TrMix=V(A, "mixed"), TrLoss=V(A, "loss"), TrSig=sum(map(sig, A)))
    for t, a in (("search", "S"), ("rescue", "R")):
        E = list(tr(t, "learned_s").values())
        w = [e["ratio"] for e in E if e["verdict"] == "win"]
        M.update({f"Tr{a}Win": V(E, "win"), f"Tr{a}Tie": V(E, "tie"), f"Tr{a}Mix": V(E, "mixed"), f"Tr{a}Lo": two(min(w)), f"Tr{a}Hi": two(max(w))})
    C, L = list(tr("rescue", "learnedc_").values()), list(tr("", "tom2c").values())
    M.update(TrCtlWin=V(C, "win"), TrCtlTie=V(C, "tie"), TrCtlMix=V(C, "mixed"), TrCtlLoss=V(C, "loss"),
             TrTomWin=V(L, "win"), TrTomTie=V(L, "tie"), TrTomMix=V(L, "mixed"))
    X = list(tr("rescue/snr-10", "learned_s").values())
    M["ColdG"], M["ColdLo"], M["ColdHi"] = f"{100 * X[0]['yg']:.0f}", f"{100 * min(e['yp'] for e in X):.0f}", f"{100 * max(e['yp'] for e in X):.0f}"
    M["ColdRLo"], M["ColdRHi"] = two(min(e["ratio"] for e in X)), two(max(e["ratio"] for e in X))
    rank_report()  # current GOSC, corrected search-only periodic grid
    # Exactness of the scheduler (analyze_exact_c.py)
    X = J("exactness_c.json").values()
    span = lambda k, d=1: f"{100 * min(x[k] for x in X):.{d}f}--{100 * max(x[k] for x in X):.{d}f}"
    n = int(sum(x["instances"] for x in X))
    M.update(EcN=f"{n // 1000}{{,}}{n % 1000:03d}", EcSlack=span("slack"), EcFull=span("exact_full"), EcNoFill=span("exact_x"),
             EcBindFull=span("bind_exact_full", 0), EcGap=f"{100 * max(x['gap_full'] for x in X):.2f}",
             EcZero=span("zero_value", 0), EcNear=span("within_e", 0))
    # Stated in the text
    assert M["RunLoss"] == M["ExtLoss"] == M["CtlLoss"] == M["TrLoss"] == 0 and M["RunSig"] == M["RunCells"] == 30
    assert sure == ["search-clustered"] and M["FinMeet"] == 5 and not n5["gosc_meets"] and M["TrCells"] == 100
    figure()
    with open(os.path.join(FIG, "numbers_c.tex"), "w") as f:
        f.writelines(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in M.items())
    print(M)
    print("mixed:", [(k, round(e["ratio"], 2), round(e["diff"], 3)) for k, e in {**ext, **runs}.items() if e["verdict"] != "win"])


def established():
    """Settings in which the 95% bootstrap interval of GOSC's margin to the target lies above zero."""
    D, rng, out = collections.defaultdict(list), np.random.default_rng(5), []
    for r in rd("c_final.jsonl"):
        if r["scheme"] == "gosc_w0.03":
            m, target = reference(r["setting"])
            D[r["setting"]].append(r[m] - target if m == "saved_fraction" else target - r[m])
    for st in HEADLINE:
        v = np.array(D[st], float)
        assert len(v) == 400
        if np.percentile(v[rng.integers(0, 400, (10000, 400))].mean(1), 2.5) > 0:
            out.append(st)
    return out


def figure():
    D, new = R.data(), collections.defaultdict(list)
    for r in rd("c_sweep.jsonl"):
        new[r["setting"], r["point"]].append((r["symbols"], r["saved_fraction"]))
    S = J("s_frozen.json")
    plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif"})
    sty = {R.ME: dict(color="#1f5fbf", marker="o", lw=1.8, label="GOSC", zorder=5),
           "whittle": dict(color="#d1495b", marker="^", lw=1.0, label="Whittle (AoI)"),
           "aoii": dict(color="#e08e0b", marker="s", lw=1.0, label="AoII"),
           "tom2c": dict(color="#7b4fa3", marker="v", lw=1.0, label="ToM2C rule"),
           "schednet": dict(color="#8c6d46", marker="P", lw=1.0, label="SchedNet"),
           "learned": dict(color="#2a8f5a", marker="D", lw=1.0, label="Learned (MAPPO)"),
           "periodic": dict(color="#555555", marker="x", lw=1.0, label="Periodic")}
    fig, ax = plt.subplots(2, 3, figsize=(7.16, 3.2))
    for a, st in zip(ax.flat, HEADLINE):
        res, target = st.startswith("rescue"), reference(st)[1]
        k = 100 if res else 1
        for s in sty:
            if s == R.ME and res:
                q = sorted(tuple(np.mean(v, 0)) for (x, _), v in new.items() if x == st and len(v) == 100)
                assert len(q) == 11
            else:
                A = {p: R.mean(v, range(100)) for p, v in D[st, s].items() if sum(i < 100 for i in v) == 100}
                if s in ("periodic", "schednet"):
                    q = []
                    for u, y in sorted(tuple(x) for x in A.values()):
                        if not q or (y > q[-1][1] if res else y < q[-1][1]):
                            q.append((u, y))
                else:
                    n = S.get(f"{st}/{s}", [None])[0]
                    q = sorted((u, y) for (sch, _), (u, y) in A.items() if n is None or sch == n)
            a.plot([u / 1e3 for u, _ in q], [k * y for _, y in q], ms=2.6, **sty[s])
        a.axhline(k * target, color="k", lw=0.7, ls=":")
        a.set_xscale("log")
        a.set_title(NAMES[st].replace("{=}", "=").replace("$-5$\\,dB", "$-5$ dB"), fontsize=8, pad=2)
        a.tick_params(labelsize=7)
        a.grid(alpha=0.25, lw=0.4)
    ax[0, 0].set_ylabel("Completion (slots)", fontsize=7.5)
    ax[1, 0].set_ylabel("Saved (%)", fontsize=7.5)
    for a in ax[1]:
        a.set_xlabel("Uplink channel uses ($\\times10^3$, log scale)", fontsize=7.5)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=7, frameon=False, fontsize=7, columnspacing=1.2, handlelength=1.8)
    fig.tight_layout(rect=(0, 0.055, 1, 1), h_pad=0.6, w_pad=0.8)
    fig.savefig(os.path.join(FIG, "fig_frontiers_c.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()
