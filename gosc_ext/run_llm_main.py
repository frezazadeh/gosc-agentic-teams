"""LLM teams (agents 0, 2, 4) with the main method gosc_goodrate at the paper's default price
1e-5, seeds 0-49, the two 3B models.  The semantic periodic missions of the earlier runs are
reused (same simulator, seeds, models).  Price and seeds were fixed before any outcome.
Requires a running Ollama server; missions with LLM fallbacks are never recorded.

    python -m gosc_ext.run_llm_main [--seeds 50]
"""
import argparse
import json
import os
import time

from gosc import llm_agent

from . import decouple  # noqa: F401
from .run import OUT, SETTINGS
from .sim import run_ext

PATH = os.path.join(OUT, "llm_main.jsonl")
CACHE = os.path.join(OUT, "llm_cache")
TEAMS = {"mixed": "qwen2.5:3b", "mixed_llama": "llama3.2:3b"}
M = "gosc_goodrate"


def mission(team, scheme, seed):
    model = TEAMS[team]
    if model not in llm_agent._CLIENTS:
        llm_agent._CLIENTS[model] = llm_agent.LLMClient(model, cache_dir=CACHE)
    out = run_ext(SETTINGS["search-W100"].with_(llm_agents=(0, 2, 4), llm_model=model, energy_price=1e-5), scheme, seed)
    return {k: v for k, v in out.items() if k not in ("curve", "value_pairs")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=50)
    a = ap.parse_args()
    done = {(r["team"], r["seed"]) for r in map(json.loads, open(PATH))} if os.path.exists(PATH) else set()
    for team in TEAMS:                       # one model at a time: no reloading on 8 GB
        for seed in range(a.seeds):
            if (team, seed) in done:
                continue
            t0 = time.time()
            o = mission(team, M, seed)
            if o["llm_fallbacks"] or not o["llm_decisions"]:
                raise SystemExit(f"{team} seed {seed}: {o['llm_fallbacks']} fallbacks, {o['llm_decisions']} decisions; not recorded")
            with open(PATH, "a") as f:
                f.write(json.dumps({**o, "team": team, "scheme": M, "seed": seed, "model": TEAMS[team], "wall_s": round(time.time() - t0, 1)}) + "\n")
            print(f"{team} seed {seed} T={o['completion_time']} uses={o['symbols']} agree={o['llm_agree']}/{o['llm_decisions']} wall={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
