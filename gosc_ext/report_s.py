"""Main table, frontier figure and macros of the extended comparison (run_s.py, run_s_runs.py) -> figures.

    python -m gosc_ext.report_s
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import run_s as R  # noqa: E402
from .report_main import FIG, NAMES, two  # noqa: E402
from .run import HEADLINE, OUT  # noqa: E402
from .validate import reference  # noqa: E402

ME = R.ME
EXT = ("periodic", "whittle", "aoii", "tom2c", "schednet", "learned")
OWN = ("periodic_good_v", "aoi_good_v", "gosc_convrate_v", "gosc_v")
TAG = dict(periodic="Per", whittle="Whi", aoii="Aoi", tom2c="Tom", schednet="Sch", learned="Lrn")
SET = dict(zip(HEADLINE, "SKCRWN"))
J = lambda n: json.load(open(os.path.join(OUT, n)))


def table(M):
    S, half, ext = J("s_final_summary.json"), [], []
    with open(os.path.join(FIG, "table_final.tex"), "w") as f:
        for st in HEADLINE:
            g, k = S[f"{st}/{ME}"], 100 if st.startswith("rescue") else 1
            c = [f"{k * g['target']:.1f}", f"{k * g['outcome']:.1f}" + ("$^\\ddagger$" if not g["meets"] else ""), f"{g['uses'] / 1e3:.2f}"]
            for s in EXT + OWN:
                e = S.get(f"{st}/{s}")
                if e is None:
                    c.append("n.r.")
                    continue
                half.append((e["ratio_ci"][1] - e["ratio_ci"][0]) / 2 / e["ratio"])
                if s in EXT:
                    ext.append(e)
                mark = ("\\star" if e["diff_ci"][1] < 0 else "\\circ" if e["diff_ci"][0] > 0 else "") + ("\\ddagger" if not e["meets"] else "") + ("=" if e["p_holm"] >= .05 else "")
                t = two(e["ratio"]) + (f"$^{{{mark}}}$" if mark else "")
                c.append(f"\\textbf{{{t}}}" if e["verdict"] == "win" else t)
            f.write(" & ".join([NAMES[st]] + c) + "\\\\\n" + ("\\midrule\n" if st == "search-clustered" else ""))
    M["FinHalf"] = f"{100 * max(half):.0f}"
    v = lambda x: sum(e["verdict"] == x for e in ext)
    M["ExtCells"], M["ExtWin"], M["ExtTie"], M["ExtMix"], M["ExtLoss"], M["ExtSig"] = len(ext), v("win"), v("tie"), v("mixed"), v("loss"), sum(e["ratio"] > 1 and e["p_holm"] < .05 for e in ext)
    for s in EXT:
        E = [S[f"{st}/{s}"] for st in HEADLINE if f"{st}/{s}" in S]
        r = [e["ratio"] for e in E]
        M[f"Fin{TAG[s]}Lo"], M[f"Fin{TAG[s]}Hi"], M[f"Fin{TAG[s]}Win"] = two(min(r)), two(max(r)), sum(e["verdict"] == "win" for e in E)
        for st in HEADLINE:
            if f"{st}/{s}" in S:
                M[TAG[s] + SET[st]] = two(S[f"{st}/{s}"]["ratio"])
    for s, n in zip(OWN, ("PerG", "AoiG", "Conv", "Jnt")):
        r = {st: S[f"{st}/{s}"]["ratio"] for st in HEADLINE if f"{st}/{s}" in S}
        M[n + "Lo"], M[n + "Hi"] = two(min(r.values())), two(max(r.values()))
        for st in r:
            M[n + SET[st]] = two(r[st])
    G = {st: S[f"{st}/{ME}"] for st in HEADLINE}
    M["FinMeet"], M["FinSure"] = sum(g["meets"] for g in G.values()), sum(g["sure"] for g in G.values())
    M["FinMissC"] = f"{G['search-clustered']['outcome'] - G['search-clustered']['target']:.1f}"
    M["LrnKd"], M["JntKd"] = f"{S['search-K10/learned']['diff']:.1f}", f"{S['search-K10/gosc_v']['diff']:.1f}"
    q = []                                                   # saving against the cheapest external scheme that meets the target
    for st in HEADLINE:
        u = min(S[f"{st}/{s}"]["uses"] for s in EXT if f"{st}/{s}" in S and S[f"{st}/{s}"]["meets"])
        if G[st]["meets"]:
            q.append(100 * (1 - G[st]["uses"] / u))
    M["SaveLo"], M["SaveHi"] = f"{min(q):.0f}", f"{max(q):.0f}"
    # stated in the text
    assert M["ExtLoss"] == 0 and M["FinMeet"] == 5 and not G["search-clustered"]["meets"] and S["search-K10/learned"]["verdict"] == "tie"
    assert not any(f"{st}/schednet" in S for st in ("search-W100", "search-K10")) and "search-W100/gosc_convrate_v" not in S
    assert {st for st in HEADLINE if S.get(f"{st}/gosc_v", {}).get("verdict") == "loss"} == {st for st in HEADLINE if S.get(f"{st}/gosc_convrate_v", {}).get("verdict") == "loss"} == {"rescue-snr-5"}


def second(M):
    D = J("s_second_summary.json")
    T, O = D["transfer"], D["objective"]
    for f, n in (("learned", "Lrn"), ("tom2c", "Tom")):
        for t, a in (("search", "S"), ("rescue", "R")):
            E = {k.split("/")[1]: e for k, e in T.items() if k.startswith(t) and k.endswith(f)}
            r = [e["ratio"] for e in E.values() if e["verdict"] == "win"]
            for x, b in (("win", "Win"), ("tie", "Tie"), ("mixed", "Mix"), ("loss", "Loss")):
                M[f"Tr{n}{a}{b}"] = sum(e["verdict"] == x for e in E.values())
            if r:
                M[f"Tr{n}{a}Lo"], M[f"Tr{n}{a}Hi"] = two(min(r)), two(max(r))
    M["TrTomRMinR"] = two(min(e["ratio"] for k, e in T.items() if k.startswith("rescue") and k.endswith("tom2c")))
    assert all(M[f"Tr{n}{a}Loss"] == 0 for n in ("Lrn", "Tom") for a in "SR") and T["rescue/snr-10/learned"]["verdict"] == T["search/K4/learned"]["verdict"] == "mixed"
    M["ObCells"] = 24
    for f, n in (("periodic", "Per"), ("whittle", "Whi"), ("aoii", "Aoi"), ("tom2c", "Tom"), ("schednet", "Sch"), ("learned", "Lrn"),
                 ("periodic_good_v", "Ptr"), ("aoi_good_v", "Atr"), ("gosc_convrate_v", "Conv"), ("gosc_v", "Joint")):
        e = list(O[f].values())
        assert len(e) == 24 and not any(x["holm"] < 0 for x in e)
        M["Ob" + n], M["Ob" + n + "Un"] = sum(x["holm"] > 0 for x in e), sum(x["sig"] < 0 for x in e)
    print("objective, uncorrected cells against GOSC:", {k: v for k, v in M.items() if k.startswith("Ob") and k.endswith("Un") and v})


def runs(M):
    E = J("s_runs_summary.json")
    v = lambda x: sum(e["verdict"] == x for e in E.values())
    M["RunCells"], M["RunWin"], M["RunTie"], M["RunMix"], M["RunLoss"] = len(E), v("win"), v("tie"), v("mixed"), v("loss")
    c = {k: e for k, e in E.items() if e["ratio"] < 1 and e["p_holm"] < .05}
    M["RunCheap"], M["RunCheapMiss"] = len(c), sum(not e["learned_meets"] for e in c.values())
    L = {k: e for k, e in E.items() if e["verdict"] == "loss"}      # the text names these settings and says "one other run"
    assert set(L) == set(c) == {"rescue-W100/s3", "rescue-W50/s3"} and not any(e["chosen"] for e in L.values())
    M["RunLossPct"] = f"{100 * (1 - min(e['ratio'] for e in L.values())):.0f}"
    assert M["RunLossPct"] == f"{100 * (1 - max(e['ratio'] for e in L.values())):.0f}"
    r = [e["ratio"] for e in E.values() if e["verdict"] == "win"]
    M["RunWinLo"], M["RunWinHi"] = two(min(r)), two(max(r))
    print("runs:", {k: (round(e["ratio"], 2), e["verdict"], e["learned_meets"]) for k, e in E.items() if e["verdict"] != "win"})


def envelope(P, res):
    out = []
    for u, y in sorted(P):
        if not out or (y > out[-1][1] if res else y < out[-1][1]):
            out.append((u, y))
    return out


def figure():
    D, S = R.data(), J("s_frozen.json")
    plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif"})
    sty = {ME: dict(color="#1f5fbf", marker="o", lw=1.8, label="GOSC", zorder=5),
           "gosc_v": dict(color="#7fb0ea", marker="o", lw=1.0, ls="--", mfc="white", label="Joint rule ($\\beta=0$)"),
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
            A = {q: R.mean(v, range(100)) for q, v in D[st, s].items() if sum(i < 100 for i in v) == 100}
            if s in ("periodic", "schednet"):
                q = envelope([(u, y) for u, y in A.values()], res)
            else:                                            # message set (with or without claims) of the frozen point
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
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=8, frameon=False, fontsize=7, columnspacing=1.1, handlelength=1.8)
    fig.tight_layout(rect=(0, 0.055, 1, 1), h_pad=0.6, w_pad=0.8)
    fig.savefig(os.path.join(FIG, "fig_frontiers_main.pdf"))
    fig.savefig(os.path.join(FIG, "fig_frontiers_main.png"), dpi=130)
    plt.close(fig)


def main():
    M = {}
    table(M)
    second(M)
    if os.path.exists(os.path.join(OUT, "s_runs_summary.json")):
        runs(M)
    else:
        M.update({k: "\\textbf{??}" for k in ("RunCells", "RunWin", "RunTie", "RunMix", "RunLoss", "RunCheap", "RunCheapMiss", "RunLossPct", "RunWinLo", "RunWinHi")})
    figure()
    with open(os.path.join(FIG, "numbers_main.tex"), "w") as f:
        f.writelines(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in M.items())
    open(os.path.join(FIG, "numbers_obj.tex"), "w").write("% merged into numbers_main.tex (report_s.py)\n")
    print(M)


if __name__ == "__main__":
    main()
