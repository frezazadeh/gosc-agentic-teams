"""Reconstruct the search-only grid, check the frozen candidates, score missing points.

python -m gosc_ext.check_periodic_objective
Raw s_objective files are retained unchanged. Use the corrected selections in
c_periodic_points.json and the additional missions in c_periodic_objective.jsonl.
"""
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
from statistics import mean

from .run import HEADLINE, OUT, SETTINGS
from .sim import run_ext

DATA = Path(OUT)


def points():
    grid = defaultdict(dict)
    for name in ("rate_aware", "filtered_periodic", "suppress_periodic"):
        source = DATA.parent / "results" / f"rev_{name}.json"
        for r in json.loads(source.read_text())["rows"]:
            scheme, param = r["scheme"], r["param"]
            if scheme in ("sem_ra", "sem_raf", "sem_ras") and r["seed"] < 100:
                tag, point = param.split("/", 1)
                grid["search-" + tag, scheme, point][r["seed"]] = r
    old = json.loads((DATA / "s_objective_points.json").read_text())
    summary = json.loads((DATA / "c_summary_all.json").read_text())
    out = {}
    for st in HEADLINE[:3]:
        def cost(v):
            assert set(v) == set(range(100))
            return mean(r["symbols"] for r in v.values()), mean(r["completion_time"] for r in v.values())
        stats = {(s, p): cost(v) for (a, s, p), v in grid.items() if a == st}
        assert len(stats) == 37
        target = summary[st + "/aoii"]["target"]
        qualified = sorted((u, k) for k, (u, y) in stats.items() if y <= 1.02 * target)[:3]
        refined = {(r["scheme"], r["point"]) for r in map(json.loads, (DATA / "s_refine.jsonl").read_text().splitlines())
                   if r["family"] == "periodic" and r["setting"] == st}
        assert {k for u, k in qualified} == refined, (st, qualified, refined)
        for w in (.0003, .001, .003, .01):
            key = f"{st}/periodic/{w}"
            best = min(stats, key=lambda a: stats[a][1] + w * stats[a][0])
            out[key] = list(best)
            if list(best) != old[key]:
                print(key, old[key], "->", best, flush=True)
    return out


def job(args):
    st, s, p, seed = args
    assert s == "sem_ra" and p.startswith("k")
    r = run_ext(SETTINGS[st].with_(sem_interval=int(p[1:])), s, seed)
    return dict(setting=st, scheme=s, point=p, seed=seed, family="periodic",
                symbols=r["symbols"], completion_time=r["completion_time"])


def main():
    selection = points()
    (DATA / "c_periodic_points.json").write_text(json.dumps(selection, indent=2) + "\n")
    output = DATA / "c_periodic_objective.jsonl"
    seen = set()
    for path in (DATA / "s_objective.jsonl", output):
        if path.exists():
            for r in map(json.loads, path.read_text().splitlines()):
                seen.add((r["setting"], r["scheme"], r["point"], r["seed"]))
    jobs = {(k.split("/")[0], *p, q) for k, p in selection.items() for q in range(14000, 14100)}
    with Pool(2) as pool, output.open("a") as f:
        for r in pool.imap(job, sorted(jobs - seen)):
            print(json.dumps(r), file=f, flush=True)


if __name__ == "__main__":
    main()
