"""Where does the objective advantage over MAPPO come from, and does the ranking survive GOSC's own variants?
28 Dec 2026. Reads stored missions only -> figures/objective_split.tex

    python -m gosc_ext.check_objective_split
"""
import json

import numpy as np

from . import report_objective_ranks as Q


def main():
    panel = Q.objectives()
    I = np.random.default_rng(28).integers(0, 100, (10000, 100))
    M = {}
    for task, tag in (("search", "S"), ("rescue", "R")):
        c = [v for (st, _), v in panel.items() if st.startswith(task)]
        g, m = (np.array([v[n] for v in c]) for n in ("GOSC", "MAPPO"))
        r = np.exp(np.log(m.mean(1) / g.mean(1)).mean())
        b = np.exp(np.log(m[:, I].mean(2) / g[:, I].mean(2)).mean(0))
        lo, hi = np.percentile(b, [2.5, 97.5])
        M["RatioMAPPO" + tag] = f"{r:.2f} [{lo:.2f}, {hi:.2f}]"
    # the four single-decision variants, evaluated in the third comparison with the earlier confirmation rule
    pts = json.loads((Q.DATA / "s_objective_points.json").read_text())
    D = {}
    for l in (Q.DATA / "s_objective.jsonl").read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            y = r["completion_time"] if r["setting"].startswith("search") else 8 * (1 - r["saved_fraction"])
            D.setdefault((r["setting"], r["scheme"], r["point"]), {})[r["seed"]] = y, r["symbols"]
    for k, (s, p) in pts.items():
        st, fam, w = k.split("/")
        if fam not in Q.LABELS:
            v = D[st, s, p]
            assert set(v) == set(range(14000, 14100)), k
            panel[st, w][fam] = np.array([y + float(w) * u for _, (y, u) in sorted(v.items())])
    names = sorted({n for v in panel.values() for n in v})
    assert len(names) == 11 and all(len(v) == 11 for v in panel.values())
    X = np.array([[v[n].mean() for n in names] for v in panel.values()])
    rank = (X.argsort(1).argsort(1) + 1).mean(0)
    order = np.argsort(rank)
    assert names[order[0]] == "GOSC"
    M["AllRankGOSC"], M["AllFirstGOSC"] = f"{rank[order[0]]:.2f}", int((X.argmin(1) == names.index("GOSC")).sum())
    print([(names[i], round(float(rank[i]), 2)) for i in order], M)
    (Q.ROOT / "figures/objective_split.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items()))


if __name__ == "__main__":
    main()
