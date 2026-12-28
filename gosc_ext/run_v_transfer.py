"""Transfer test of the final points (protocol in run_side_v.py; rules in run_transfer.py)."""
import collections
import json
import os
from multiprocessing import Pool

from . import adaptive, decouple, learned, run_v  # noqa: F401  (run_v registers learned_s0..4)
from .analyze_decouple import holm
from .report_second import cmp
from .run import OUT, SETTINGS
from .run_delay import run
from .run_transfer import COND
from .validate import point_kw

PATH, SEEDS = os.path.join(OUT, "v_transfer.jsonl"), range(11000, 11100)


def main(workers=6):
    F = json.load(open(os.path.join(OUT, "v_frozen.json")))
    P = {t: {f: F[f"{t}-W100/{f}"][:2] for f in ("gosc_goodrate_v", "learned")} for t in ("search", "rescue")}
    print("points", P, flush=True)
    rows = [dict(setting=f"{t}/{c}", family=f, scheme=s, point=p, cfg=SETTINGS[f"{t}-W100"].with_(**{**kw, **point_kw(p)}))
            for t in P for c, kw in COND.items() for f, (s, p) in P[t].items()]
    with Pool(workers) as pool:
        run(pool, [(r, s) for s in SEEDS for r in rows], PATH)
    D = collections.defaultdict(dict)
    for r in map(json.loads, open(PATH)):
        D[r["setting"], r["family"]][r["seed"]] = r
    res = {}
    for t in P:
        m = "completion_time" if t == "search" else "saved_fraction"
        for c in COND:
            g, p = ({k: [D[f"{t}/{c}", f][i][k] for i in SEEDS] for k in ("symbols", m)} for f in ("gosc_goodrate_v", "learned"))
            res[f"{t}/{c}"] = cmp(g, p, m, 0.0)
    h, tot = holm({k: e["p"] for k, e in res.items()}), collections.Counter()
    for k, e in res.items():
        lo, hi = e["dci"]
        sig = h[k] < 0.05
        v = "tie" if not sig else ("win" if hi >= 0 else "mixed") if e["ratio"] > 1 else ("loss" if lo <= 0 else "mixed")
        e.update(p_holm=h[k], verdict=v)
        tot[k.split("/")[0], v] += 1
        print(f"{k:16s} GOSC {e['yg']:.3f} ({e['ug']:.0f}) learned {e['yp']:.3f} ({e['up']:.0f}) ratio {e['ratio']:.2f} [{e['ci'][0]:.2f}, {e['ci'][1]:.2f}] pH {h[k]:.4f} GOSC better by {e['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}] {v}", flush=True)
    print({"/".join(k): n for k, n in tot.items()})
    json.dump(res, open(os.path.join(OUT, "v_transfer_summary.json"), "w"), indent=1, default=float)
