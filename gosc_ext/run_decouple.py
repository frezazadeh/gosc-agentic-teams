"""Joint versus sequential decisions at matched cost.

Fixed before the results were seen:
  sweep     evaluation seeds 0-99, six headline settings.  GOSC, D1, D2: 7 prices;
            D3: 5 periods x 3 rate prices; D4: 4 ages x 3 rate prices (so D3/D4 are
            tuned over more points than GOSC).
  validate  fresh seeds 3000-3099: the cheapest point of each scheme whose mean outcome
            meets the setting's target on the evaluation seeds, frozen (rule of Table IV).
  Analysis (analyze_decouple.py): cost ratio at the common target on the frontiers and
            for the frozen points, paired bootstrap, Holm over settings x comparators.

GOSC rows that already exist (same simulator, seeds and prices) are reused.

    python -m gosc_ext.run_decouple [--phase sweep|validate|both] [--workers 6]
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

from . import decouple  # noqa: F401  (registers gosc_convrate, gosc_goodrate, periodic_uep)
from .run import ETA_RESCUE, ETA_SEARCH, SETTINGS, HEADLINE
from .sim import run_ext
from .validate import OUT, FRESH, fresh, point_kw, reference, select

JSONL = os.path.join(OUT, "decouple.jsonl")
PRICED = ("gosc", "gosc_convrate", "gosc_goodrate")
TRIGGERED = {"periodic_uep": (1, 2, 4, 8, 16), "aoi_uep": (2, 4, 8, 16)}  # A=1 is k=1
RATE_PRICES = (1e-5, 1e-4, 1e-3)
ALL = PRICED + tuple(TRIGGERED)


def etas(setting):
    return ETA_RESCUE if setting.startswith("rescue") else ETA_SEARCH


def rows_for(setting):
    base = SETTINGS[setting]
    rows = []
    for scheme in PRICED:
        for e in etas(setting):
            rows.append(dict(setting=setting, family=scheme, scheme=scheme,
                             point=f"eta{e}", cfg=base.with_(energy_price=e)))
    for scheme, ks in TRIGGERED.items():
        for k in ks:
            for e in RATE_PRICES:
                rows.append(dict(setting=setting, family=scheme, scheme=scheme, point=f"k{k}/eta{e}",
                                 cfg=base.with_(sem_interval=k, energy_price=e)))
    return rows


def key(r):
    return (r["setting"], r["scheme"], r["point"], r["seed"])


def done_keys():
    seen = set()
    if os.path.exists(JSONL):
        with open(JSONL) as f:
            for line in f:
                try:
                    seen.add(key(json.loads(line)))
                except Exception:
                    pass
    return seen


def _job(args):
    row, seed = args
    o = run_ext(row["cfg"], row["scheme"], seed)
    meta = {k: v for k, v in row.items() if k != "cfg"}
    keep = ("completion_time", "saved_fraction", "symbols", "bits", "ul_tx",
            "total_symbols", "completed")
    return {**meta, "seed": seed, **{k: o[k] for k in keep if k in o}}


def sweep(pool, seeds):
    seen = done_keys()
    jobs = []
    for s in seeds:   # seed-major order: a partial file is balanced over all points
        for st in HEADLINE:
            for row in rows_for(st):
                if (st, row["scheme"], row["point"], s) not in seen:
                    jobs.append((row, s))
    print(f"sweep: {len(jobs)} missions to run ({len(seen)} already done)", flush=True)
    with open(JSONL, "a") as f:
        for i, out in enumerate(pool.imap_unordered(_job, jobs, chunksize=4), 1):
            f.write(json.dumps(out) + "\n")
            if i % 200 == 0:
                f.flush()
                print(f"  {i}/{len(jobs)}", flush=True)


def import_gosc():
    """Reuse existing GOSC missions (journal frontier / exact-value arm)."""
    seen, keep = done_keys(), ("completion_time", "saved_fraction", "symbols", "bits", "completed")
    with open(os.path.join(OUT, "..", "results", "rev_frontier.json")) as f:
        src = [("search-W100", r["param"].split("/")[1], r) for r in json.load(f)["rows"]
               if r["scheme"] == "gosc" and r["param"].startswith("W100/")]
    with open(os.path.join(OUT, "noise.jsonl")) as f:
        src += [(r["setting"], r["point"], r) for r in map(json.loads, f) if r.get("arm") == "exact"]
    n = 0
    with open(JSONL, "a") as f:
        for st, p, r in src:
            if (st, "gosc", p, r["seed"]) not in seen:
                f.write(json.dumps(dict(setting=st, family="gosc", scheme="gosc", point=p, seed=r["seed"],
                                        reused=True, **{k: r[k] for k in keep if k in r})) + "\n")
                n += 1
    print("reused GOSC missions:", n, flush=True)


def load():
    rows = []
    with open(JSONL) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def validate(pool):
    rows = load()
    res = {}
    for st in HEADLINE:
        metric, target = reference(st)
        base = SETTINGS[st]
        entry = {"target": target, "metric": metric}
        for scheme in ALL:
            b = select(rows, st, scheme, metric, target)
            if b is None:
                entry[scheme] = None
                continue
            _, sch, p = b
            entry[scheme] = {"scheme": sch, "point": p,
                             **fresh(pool, base.with_(**point_kw(p)), sch)}
        res[st] = entry
        print("validate", st, {s: (entry[s]["point"], round(float(np.mean(entry[s][metric])), 2),
                                    round(float(np.mean(entry[s]["symbols"])), 0))
                               if entry.get(s) else None
                               for s in ALL}, flush=True)
    with open(os.path.join(OUT, "validate_decouple.json"), "w") as f:
        json.dump(res, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["sweep", "validate", "both"], default="both")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=100)
    args = ap.parse_args()
    with Pool(args.workers) as pool:
        if args.phase in ("sweep", "both"):
            import_gosc()
            sweep(pool, range(args.seeds))
        if args.phase in ("validate", "both"):
            validate(pool)


if __name__ == "__main__":
    main()
