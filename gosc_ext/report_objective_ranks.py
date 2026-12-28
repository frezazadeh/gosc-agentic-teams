"""Paired simultaneous rank bounds for the seven methods in the mission-objective comparison.

Run python3 gosc_ext/report_objective_ranks.py from the project root.
Run check_search_objective and check_periodic_objective first. The historical
search panel is retained only for an audit of the confirmation-rule change.
"""
import json
from collections import defaultdict
from pathlib import Path
from itertools import combinations
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results_r2"
LABELS = {"gosc_goodrate_v": "GOSC", "learned": "MAPPO", "tom2c": "ToM2C",
          "schednet": "SchedNet", "aoii": "AoII", "whittle": "Whittle", "periodic": "Periodic"}


def objectives(final_search=True):
    points = json.loads((DATA / "s_objective_points.json").read_text())
    points.update(json.loads((DATA / "c_periodic_points.json").read_text()))
    rescue = json.loads((DATA / "c_objective_points.json").read_text())
    missions = defaultdict(dict)
    files = ["s_objective.jsonl", "c_objective.jsonl", "c_periodic_objective.jsonl"]
    if final_search:
        files.append("c_objective_search.jsonl")
    for name in files:
        for line in (DATA / name).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            st = r["setting"]
            loss = r["completion_time"] if st.startswith("search") else 8 * (1 - r["saved_fraction"])
            sample = missions[st, r["scheme"], r["point"]]
            assert r["seed"] not in sample
            sample[r["seed"]] = loss, r["symbols"]

    scores = defaultdict(dict)
    for key, (scheme, point) in points.items():
        st, family, weight = key.split("/")
        if family not in LABELS:  # exclude the four within-GOSC ablations
            continue
        if family == "gosc_goodrate_v" and st.startswith("rescue"):
            scheme = "gosc_w0.03"
            point = rescue[f"{st}/{scheme}/{weight}"]
        if family == "gosc_goodrate_v" and st.startswith("search") and final_search:
            scheme = "gosc_w0.03"
        sample = missions[st, scheme, point]
        assert set(sample) == set(range(14000, 14100)), key
        scores[st, weight][LABELS[family]] = np.array([y + float(weight) * u for _, (y, u) in sorted(sample.items())])
    assert len(scores) == 24
    return scores


def rank_bounds(x, boot):
    """Project simultaneous intervals for all pairwise differences onto ranks.

    x: seed x case x method. boot: bootstrap means, replicate x case x method.
    Fixed empirical SEs standardize *centered* bootstrap errors. One two-sided
    critical value for all 24 * 21 contrasts. Lower objectives are better.
    """
    pairs = list(combinations(range(x.shape[2]), 2))
    peak = np.zeros(len(boot))
    limits = []
    for i, j in pairs:
        d = x[:, :, i] - x[:, :, j]
        se = d.std(0, ddof=1) / np.sqrt(len(x))
        assert np.all(se > 0)
        err = boot[:, :, i] - boot[:, :, j] - d.mean(0)
        peak = np.maximum(peak, np.max(np.abs(err / se), axis=1))
        limits.append((i, j, d.mean(0), se))
    critical = np.quantile(peak, .95)
    lo = np.ones(x.shape[1:], int)
    hi = np.full(x.shape[1:], x.shape[2], int)
    for i, j, d, se in limits:
        worse, better = d > critical*se, d < -critical*se
        lo[:, i] += worse
        hi[:, j] -= worse
        lo[:, j] += better
        hi[:, i] -= better
    return lo.mean(0), hi.mean(0), critical


def target_margins():
    """Pointwise CIs for GOSC relative to fixed reference targets, main trial."""
    summary = json.loads((DATA / "c_summary_all.json").read_text())
    margins = defaultdict(dict)
    for line in (DATA / "c_final.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["scheme"] != "gosc_w0.03":
            continue
        st = row["setting"]
        ref = summary[st + "/aoii"]
        d = row[ref["metric"]] - ref["target"]
        margins[st][row["seed"]] = 100*d if st.startswith("rescue") else -d
    assert len(margins) == 6
    idx = np.random.default_rng(5).integers(0, 400, (10000, 400))
    out = {}
    for st, v in margins.items():
        assert set(v) == set(range(21000000, 21000400))
        y = np.array([v[i] for i in sorted(v)])
        out[st] = [float(y.mean()), *np.percentile(y[idx].mean(1), [2.5, 97.5]).tolist()]
    return out


def evaluate(panel):
    names = list(LABELS.values())
    x = np.array([[case[k] for k in names] for case in panel.values()]).transpose(2, 0, 1)
    assert x.shape == (100, 24, 7)
    avg = x.mean(0)
    assert np.all(np.diff(np.sort(avg, axis=1), axis=1) > 0)
    ranks = avg.argsort(axis=1).argsort(axis=1) + 1
    # Resample entire seeds, preserving dependence across tasks, settings and prices.
    rng = np.random.default_rng(20261228)
    counts = rng.multinomial(100, np.full(100, .01), size=10000)
    boot = (counts @ x.reshape(100, -1) / 100).reshape(-1, 24, 7)
    lo, hi, crit = rank_bounds(x, boot)
    # Geometric mean of within-case ratios relative to GOSC. A separate
    # max statistic gives simultaneous intervals over the six comparators.
    assert names[0] == "GOSC" and np.all(boot > 0)
    lr = np.log(avg[:, 1:] / avg[:, :1]).mean(0)
    err = np.log(boot[:, :, 1:] / boot[:, :, :1]).mean(1) - lr
    se = err.std(0, ddof=1)
    radius = np.quantile(np.max(np.abs(err / se), axis=1), .95) * se
    ratios = {n: np.exp([v, v-r, v+r]).tolist() for n, v, r in zip(names[1:], lr, radius)}
    search = np.array([st.startswith("search") for st, _ in panel])
    assert search.sum() == 12
    summary = {}
    for i, name in enumerate(names):
        summary[name] = dict(search=ranks[search, i].mean(), rescue=ranks[~search, i].mean(),
                             overall=ranks[:, i].mean(), first=int(sum(ranks[:, i] == 1)),
                             lower=lo[i], upper=hi[i])
    return dict(ranks=summary, critical=crit, ratios=ratios, margins=target_margins())


def paired_tests(panel):
    """Two-sided paired bootstrap tail areas with Holm adjustment per comparator."""
    rng = np.random.default_rng(11)
    idx = rng.integers(0, 100, size=(10000, 100))
    result = {}
    for name in list(LABELS.values())[1:]:
        tests = {}
        for (st, w), methods in panel.items():
            d = methods[name] - methods["GOSC"]
            v = d[idx].mean(1)
            p = min(1., 2 * min(np.mean(v <= 0), np.mean(v >= 0)) + .0001)
            tests[st + "/" + w] = dict(diff=d.mean(), p=p)
        bound = 0.
        for n, row in enumerate(sorted(tests.values(), key=lambda e: e["p"])):
            bound = max(bound, min(1., (len(tests)-n) * row["p"]))
            row["holm"] = bound
        result[name] = tests
    return result


def significance_macros(tests):
    values = {"ObCells": 24}
    for name, tag in zip(list(LABELS.values())[1:], ("Lrn", "Tom", "Sch", "Aoi", "Whi", "Per")):
        rows = tests[name]
        assert len(rows) == 24
        assert not any(e["holm"] < .05 and e["diff"] < 0 for e in rows.values()), name
        values["Ob" + tag] = int(sum(e["holm"] < .05 and e["diff"] > 0 for e in rows.values()))
    raw = [k for k, e in tests["MAPPO"].items() if e["diff"] < 0 and e["p"] < .05]
    assert all(k.startswith("search-K10/") for k in raw)
    values["ObLrnUn"] = len(raw)
    return values


def main():
    panel = objectives()
    report = evaluate(panel)
    initial = objectives(False)
    report["max_search_shift"] = max(abs(panel[k]["GOSC"].mean() - initial[k]["GOSC"].mean())
                                     for k in panel if k[0].startswith("search"))
    report["case_means"] = {f"{st}/{w}": {n: v.mean() for n, v in scores.items()}
                            for (st, w), scores in panel.items()}
    report["tests"] = paired_tests(panel)
    report["counts"] = significance_macros(report["tests"])
    (DATA / "objective_inference.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k,v in report.items() if k not in ("tests", "case_means")}, indent=2))
    write_table(report)


def write_table(report):
    ranks = report["ranks"]
    order = sorted(ranks, key=lambda n: ranks[n]["overall"])
    assert order[:2] == ["GOSC", "MAPPO"], "Review the ranking claims"
    lines = [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in report["counts"].items()]
    ratio, lo, hi = report["ratios"]["MAPPO"]
    for tag, v in zip(("MAPPO", "Lower", "Upper"), (ratio, lo, hi)):
        lines.append(rf"\newcommand{{\Ratio{tag}}}{{{v:.3f}}}")
    for name in order[:2]:
        lines.append(rf"\newcommand{{\{name}First}}{{{ranks[name]['first']}}}")
        lines.append(rf"\newcommand{{\{name}Rank}}{{{ranks[name]['overall']:.2f}}}")
    lines.append(r"\newcommand{\ObjectiveRows}{%")
    for name in order:
        r = ranks[name]
        # Round outwards to keep bounds conservative.
        low, high = np.floor(100*r["lower"])/100, np.ceil(100*r["upper"])/100
        row = [name] + [f"{r[k]:.2f}" for k in ("search", "rescue", "overall")]
        row += [f"[{low:.2f}, {high:.2f}]", str(r["first"])]
        if name == "GOSC":
            row.append("1.00")
        else:
            ratio, left, right = report["ratios"][name]
            row.append(f"{ratio:.2f} [{left:.2f}, {right:.2f}]")
        if name == order[0]:
            row = [rf"\textbf{{{v}}}" for v in row]
        lines.append(" & ".join(row) + r"\\")
    lines.append("}")
    (ROOT / "figures/objective_ranks.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
