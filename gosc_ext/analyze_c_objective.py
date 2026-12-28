"""Mission objective (3) in rescue, J = 8 (1 - saved fraction) + w * channel uses, seeds 14000-14099: the GOSC of run_c.py
(c_objective.jsonl) against the stored missions of the third comparison (s_objective.jsonl), paired by seed.
Every scheme uses its best swept point of seeds 0-99 for each weight.  Differences: 95% bootstrap intervals, uncorrected."""
import collections
import json

import numpy as np

R, ME = "results_r2/", "gosc_w0.03"


def main():
    P = json.load(open(R + "s_objective_points.json"))
    C = json.load(open(R + "c_objective_points.json"))
    D = collections.defaultdict(dict)
    for f in ("s_objective.jsonl", "c_objective.jsonl"):
        for x in open(R + f):
            if x.strip():
                r = json.loads(x)
                D[r["setting"], r["scheme"], r["point"]][r["seed"]] = (r["symbols"], r.get("saved_fraction"))
    idx = np.random.default_rng(0).integers(0, 100, (10000, 100))
    out, tot = {}, collections.defaultdict(collections.Counter)
    for k, p in C.items():
        st, _, w = k.split("/")

        def J(s, q):
            d = D[st, s, q]
            assert len(d) == 100, (st, s, q, len(d))
            a = np.array([d[i] for i in range(14000, 14100)], float)
            return 8 * (1 - a[:, 1]) + float(w) * a[:, 0]
        g, row = J(ME, p), {}
        for k2, (s, q) in P.items():
            st2, lab, w2 = k2.split("/")
            if st2 == st and float(w2) == float(w):
                x = J(s, q)
                lo, hi = np.percentile((x - g)[idx].mean(1), [2.5, 97.5])
                v = "gosc lower" if lo > 0 else "gosc higher" if hi < 0 else "n.s."
                row[lab] = dict(scheme=s, point=q, J=float(x.mean()), lo=float(lo), hi=float(hi), verdict=v)
                tot[lab][v] += 1
        out[f"{st}/{w}"] = dict(gosc=float(g.mean()), point=p, others=row)
        old = {a: b for a, b in row.items() if not a.startswith("gosc")}
        b = min(old, key=lambda a: old[a]["J"])
        print(f"{st:13} w={w:7} GOSC {g.mean():.3f}  MAPPO {row['learned']['J']:.3f} [{row['learned']['lo']:+.2f}, {row['learned']['hi']:+.2f}]"
              f"  best external {b} {old[b]['J']:.3f} [{old[b]['lo']:+.2f}, {old[b]['hi']:+.2f}]")
    for a, b in sorted(tot.items()):
        print(f"{a:18}", dict(b))
    json.dump(out, open(R + "c_objective_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
