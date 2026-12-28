"""Tables, figure and macros of the main-method results -> figures (never typed by hand).

    python -m gosc_ext.report_main
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from experiments.plot_revision import _envelope, load as jload, table  # noqa: E402

from .run import HEADLINE, OUT  # noqa: E402
from .run_decouple import load  # noqa: E402
from .validate import reference  # noqa: E402

FIG = os.path.join(OUT, "..", "figures")
os.makedirs(FIG, exist_ok=True)
ME = "gosc_goodrate_v"     # final test of run_v.py (seeds 10000-10399)
NAMES = {"search-W100": "Search", "search-K10": "Search, $K{=}10$", "search-clustered": "Search, clustered",
         "rescue-W100": "Rescue", "rescue-W50": "Rescue, $W{=}50$", "rescue-snr-5": "Rescue, $-5$\\,dB"}
COLS = ("periodic", "whittle", "aoii", "learned", "periodic_uep_v", "aoi_uep_v", "gosc_convrate_v", "gosc_v")
J = lambda n: json.load(open(os.path.join(OUT, n)))
two = lambda x: f"{x:.1f}" if x >= 10 else f"{x:.2f}"


def final_table(M):
    S, half = J("v_final_summary.json"), []
    with open(os.path.join(FIG, "table_final.tex"), "w") as f:
        for st in HEADLINE:
            g = S[f"{st}/{ME}"]
            k = 100 if st.startswith("rescue") else 1
            c = [f"{k * g['target']:.1f}", f"{k * g['outcome']:.1f}" + ("$^\\ddagger$" if not g["meets"] else ""), f"{g['uses'] / 1e3:.1f}"]
            for s in COLS:
                e = S.get(f"{st}/{s}")
                if e is None:
                    c.append("n.r.")
                    continue
                half.append((e["ratio_ci"][1] - e["ratio_ci"][0]) / 2 / e["ratio"])
                assert e["p_holm"] < 0.05
                mark = ("\\star" if e["diff_ci"][1] < 0 else "\\circ" if e["diff_ci"][0] > 0 else "") + ("\\ddagger" if not e["meets"] else "")
                t = two(e["ratio"]) + (f"$^{{{mark}}}$" if mark else "")
                c.append(f"\\textbf{{{t}}}" if e["verdict"] == "win" else t)
            f.write(" & ".join([NAMES[st]] + c) + "\\\\\n" + ("\\midrule\n" if st == "search-clustered" else ""))
    M["FinHalf"] = f"{100 * max(half):.0f}"
    for s, n in (("periodic", "Per"), ("whittle", "Whi"), ("aoii", "Aoi"), ("learned", "Lrn")):
        r = [S[f"{st}/{s}"]["ratio"] for st in HEADLINE]
        M[f"Fin{n}Lo"], M[f"Fin{n}Hi"] = two(min(r)), two(max(r))
        M[f"Fin{n}Win"] = sum(S[f"{st}/{s}"]["verdict"] == "win" for st in HEADLINE)
    print({st: (round(S[f"{st}/learned"]["ratio"], 2), S[f"{st}/learned"]["verdict"]) for st in HEADLINE})
    L = {st: S[f"{st}/learned"] for st in HEADLINE}
    for k, n in (("search-W100", "S"), ("search-K10", "K"), ("search-clustered", "C"), ("rescue-W100", "R"), ("rescue-W50", "W"), ("rescue-snr-5", "N")):
        M["Lrn" + n] = two(L[k]["ratio"])
    M["LrnKd"], M["LrnRd"], M["LrnWd"] = f"{L['search-K10']['diff']:.1f}", f"{100 * L['rescue-W100']['diff']:.1f}", f"{100 * L['rescue-W50']['diff']:.1f}"
    M["LrnWin"], M["LrnLoss"] = (sum(e["verdict"] == v for e in L.values()) for v in ("win", "loss"))
    M["FinMeet"] = sum(S[f"{st}/{ME}"]["meets"] for st in HEADLINE)
    JR = [S[f"{st}/gosc_v"]["ratio"] for st in HEADLINE]
    M["JntHi"], M["JntLo"] = two(max(JR)), two(min(JR))
    r = [S[f"{st}/{s}"]["ratio"] for st in HEADLINE for s in ("periodic_uep_v", "aoi_uep_v")]
    M["FinTrigLo"], M["FinTrigHi"] = two(min(r)), f"{max(r):.0f}"
    r = [S[f"{st}/gosc_convrate_v"]["ratio"] for st in HEADLINE if f"{st}/gosc_convrate_v" in S]
    M["FinConvLo"], M["FinConvHi"] = two(min(r)), two(max(r))
    M["FinSure"] = sum(S[f"{st}/{ME}"]["sure"] for st in HEADLINE)


def runs(M):
    """All five training runs of the learned scheduler on the final seeds (run_v_runs.py)."""
    R = J("v_runs_summary.json")
    v = lambda x: sum(e["verdict"] == x for e in R.values())
    M["RunCells"], M["RunWin"], M["RunTie"], M["RunMix"], M["RunLoss"] = len(R), v("win"), v("tie"), v("mixed"), v("loss")
    cheap = [e for e in R.values() if e["ratio"] < 1 and e["p_holm"] < 0.05]
    M["RunCheap"] = len(cheap)
    assert len(R) == 30 and M["RunLoss"] == 0 and all(not e["learned_meets"] and e["dci"][0] > 0 for e in cheap)   # stated in the text


def frontier_fig():
    rd = lambda n: [json.loads(x) for x in open(os.path.join(OUT, n))]
    new, F = rd("v_sweep.jsonl"), J("v_frozen.json")
    rows = load() + rd("delay_sweep.jsonl") + rd("v_learned_sweep.jsonl") + new
    per = [table(jload(n)) for n in ("rate_aware", "filtered_periodic", "suppress_periodic", "rescue")]
    plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif"})
    sty = {ME: dict(color="#1f5fbf", marker="o", lw=1.8, label="GOSC", zorder=5),
           "gosc_v": dict(color="#7fb0ea", marker="o", lw=1.0, ls="--", mfc="white", label="Joint rate selection ($\\beta=0$)"),
           "whittle": dict(color="#d1495b", marker="^", lw=1.0, label="Whittle index (AoI)"),
           "aoii": dict(color="#e08e0b", marker="s", lw=1.0, label="AoII"),
           "learned": dict(color="#2a8f5a", marker="D", lw=1.0, label="Learned (MAPPO)"),
           "per": dict(color="#555555", marker="x", lw=1.0, label="Tuned periodic")}
    fig, ax = plt.subplots(2, 3, figsize=(7.16, 3.05))
    for a, st in zip(ax.flat, HEADLINE):
        m, target = reference(st)
        k = 100 if st.startswith("rescue") else 1
        for s in (ME, "gosc_v", "whittle", "aoii", "learned"):
            P = {}
            for r in rows:
                if r["setting"] == st and r["scheme"] == F[f"{st}/{s}"][0]:
                    P.setdefault(r["point"], []).append((r["symbols"] / 1e3, k * r[m]))
            q = np.array(sorted(np.mean(v, 0).tolist() for v in P.values() if len(v) == 100))
            a.plot(q[:, 0], q[:, 1], ms=3, **sty[s])
        key = st.replace("search-", "")
        pts = [v for t in per for (sch, p), v in t.items()
               if t is not per[3] and p.startswith(key + "/") and sch in ("sem_ra", "sem_raf", "sem_ras")
               or (st.startswith("rescue") and t is per[3] and sch == "sem_ra" and p.startswith(st[7:] + "/"))]
        if k == 100:                                         # the same schedules without claims
            P = {}
            for r in new:
                if r["setting"] == st and r["family"] == "periodic":
                    P.setdefault((r["scheme"], r["point"]), []).append(r)
            pts += list(P.values())
        e = _envelope(pts, m, k == 100, float(k))
        a.plot([x for x, _ in e], [y for _, y in e], ms=3, **sty["per"])
        a.axhline(k * target, color="k", lw=0.7, ls=":")
        a.set_xscale("log")
        a.set_title(NAMES[st].replace("{=}", "=").replace("$-5$\\,dB", "$-5$ dB"), fontsize=8, pad=2)
        a.tick_params(labelsize=7)
        a.grid(alpha=0.25, lw=0.4)
    ax[0, 0].set_ylabel("Completion (slots)", fontsize=7.5)
    ax[1, 0].set_ylabel("Saved (%)", fontsize=7.5)
    for a in ax[1]:
        a.set_xlabel("Uplink channel uses ($\\times10^3$, log scale)", fontsize=7.5)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=6, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.055, 1, 1), h_pad=0.6, w_pad=0.8)
    fig.savefig(os.path.join(FIG, "fig_frontiers_main.pdf"))
    fig.savefig(os.path.join(FIG, "fig_frontiers_main.png"), dpi=130)
    plt.close(fig)


def transfer(M):
    T = J("v_transfer_summary.json")
    v = lambda t, x: [e for k, e in T.items() if k.startswith(t) and e["verdict"] == x]
    s = [e["ratio"] for e in v("search", "win")]
    M["TrCond"], M["TrSWin"], M["TrSLo"], M["TrSHi"] = len(T), len(s), two(min(s)), two(max(s))
    M["TrRWin"], M["TrRLoss"], M["TrRMix"] = (len(v("rescue", x)) for x in ("win", "loss", "mixed"))
    r = [e["ratio"] for e in v("rescue", "loss")]
    M["TrRLo"], M["TrRHi"], M["TrROne"] = two(min(r)), two(max(r)), two(T["rescue/snr-10"]["ratio"])
    # stated in the text
    assert (M["TrSWin"], M["TrRWin"], M["TrRLoss"], M["TrRMix"]) == (10, 1, 7, 1) and T["rescue/snr-10"]["verdict"] == "win"
    print("transfer", {k: (e["verdict"], round(e["ratio"], 2), np.round(e["dci"], 3).tolist()) for k, e in T.items()})


def main():
    M = {}
    final_table(M)
    runs(M)
    if os.path.exists(os.path.join(OUT, "v_transfer_summary.json")):
        transfer(M)
    frontier_fig()
    with open(os.path.join(FIG, "numbers_main.tex"), "w") as f:
        for k, x in M.items():
            f.write(f"\\newcommand{{\\{k}}}{{{x}}}\n")
    print(M)


if __name__ == "__main__":
    main()
