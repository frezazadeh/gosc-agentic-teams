# GOSC: Resource-Efficient Semantic Communication for Heterogeneous Agentic Teams

Simulator, configurations, per-mission results, trained baseline policies and cached LLM
responses for the paper

> F. Rezazadeh, H. Chergui, L. Liu, and M. Debbah, "Resource-Efficient Semantic
> Communication for Heterogeneous Agentic Teams," submitted for publication.

Teams of autonomous agents, including large language model (LLM) agents, must coordinate
over scarce and unreliable wireless links. **GOSC** (goal-oriented semantic communication)
is a training-free scheduler. It sends a message when the message's expected value to the
team exceeds the price of the channel uses needed to deliver it, at the rate with the
highest goodput. An edge broadcast of the team's shared knowledge closes the loop. The use
case is multi-UAV search and rescue over a block-fading uplink.

This version replaces the earlier rule that chose messages and rates jointly. In our
comparisons, adapting the rate to the message value brought no consistent gain; most
savings came from deciding *what* to send and *when* by value. The earlier rule is kept as
a baseline.

## Contents

| Path | What it contains |
|---|---|
| `gosc/` | Base simulator: world and sensing, beliefs, block-fading channel, message formats, planner and LLM agents, value functions, the earlier joint scheduler and the periodic baselines |
| `gosc_ext/` | Current scheduler (`confirm.py`, scheme `gosc_w0.03`; goodput rule in `delay.py`), further baselines, experiments, statistics, tables and figures |
| `experiments/` | Campaigns and plots of the first evaluation; some of its results serve as targets and tuning grids |
| `tests/`, `tests_ext/` | Unit and regression tests |
| `results/`, `results_r2/` | Per-mission results (large files gzip-compressed), trained policies (`results_r2/learned/`, `results_r2/dispatch/`) and cached LLM responses (`llm_cache/`) |
| `scripts/unpack_results.sh` | Decompresses the result files |

Baselines: tuned periodic semantic schedules, Whittle-index and age-of-incorrect-information
triggers (`gosc_ext/delay.py`), rules adapted from ToM2C and SchedNet (`gosc_ext/sota.py`),
five training runs of a MAPPO scheduler (`gosc_ext/learned.py`) and an end-to-end SchedNet on
a separate one-slot task (`gosc_ext/dispatch_schednet.py`).

## Installation

Python 3.9 or later.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install torch                           # only for training and tests_ext/test_sota.py
./scripts/unpack_results.sh                           # decompress the large result files
.venv/bin/python -m pytest -q tests tests_ext         # 200 tests
```

Run one mission with the current scheduler or with the earlier joint rule:

```bash
.venv/bin/python -c "from gosc_ext.run_c import ME; from gosc_ext.sim import run_ext; from gosc_ext.config import ExtConfig; print(run_ext(ExtConfig(), ME, 0))"
.venv/bin/python -m gosc.simulator --scheme gosc --seed 0
```

## Reproducing the paper

The scripts below read the stored missions and write tables, numbers and figures to
`figures/`. No mission is simulated again.

```bash
.venv/bin/python -m gosc_ext.report                   # numbers_r2
.venv/bin/python -m gosc_ext.report_r3                # numbers_r3
.venv/bin/python -m gosc_ext.report_c                 # main table, frontier figure, numbers_c
.venv/bin/python -m gosc_ext.report_second_c          # overheads, value errors, LLM teams
.venv/bin/python -m gosc_ext.report_objective_ranks   # mission objective
.venv/bin/python -m gosc_ext.check_objective_split    # mission objective by task
```

| Paper item | Produced by | Results (`results_r2/`) |
|---|---|---|
| Main comparison (Table III) | `run_c.py`, `run_c_extra.py`, `report_c.py` | `c_final`, `c_extra`, `c_summary_all.json` |
| Tuned competitors at their operating points | `run_s.py`, `run_s_runs.py` | `s_sweep`, `s_refine`, `s_frozen.json` |
| Mission objective (Table IV) | `run_c_side.py objective`, `check_periodic_objective.py`, `check_search_objective.py`, `report_objective_ranks.py`, `check_objective_split.py` | `c_objective*`, `s_objective*`, `objective_inference.json` |
| Outcome versus channel uses (Figure 2) | `run_c_side.py sweep`, `report_c.py` | `c_sweep`, `s_sweep`, `v_learned_sweep` |
| One decision replaced, confirmation weight | `run_c_side.py vtune` / `vfinal` / `vreport` | `c_vtune`, `c_vfinal`, `c_vsummary.json` |
| Unseen conditions | `run_c_transfer.py` | `c_transfer`, `c_transfer_summary.json` |
| Value errors, overheads (Table V), resource blocks, shared uplink | `run_main.py`, `run_side_v.py`, `run_c_side.py side`, `report_second_c.py` | `main_*`, `side_v_*`, `c_side_*`, `validate_c_*.json` |
| LLM teams | `run_llm_main.py` | `llm_main.jsonl`, `llm_cache/` |
| Equal-budget dispatch | `dispatch_schednet.py`, `check_dispatch_large.py` | `dispatch/`, `dispatch_large.json` |
| Learned schedulers (training) | `train_learned.py`, `train_schednet.py` | `learned/` |

To simulate again, run the scripts in the second column (`python -m gosc_ext.<name>`; the
phases are listed in each file). They resume from the stored rows, so work in a copy
without the corresponding output files. The complete campaign takes days on a laptop.

## LLM agents

Three of the six agents can be driven by an open-source LLM served locally by
[Ollama](https://ollama.com) (Qwen2.5-3B and Llama-3.2-3B in the paper). Every LLM decision
is cached, keyed by model and prompt. The LLM missions therefore replay without Ollama. To
query the models again:

```bash
ollama serve &
ollama pull qwen2.5:3b && ollama pull llama3.2:3b
.venv/bin/python -m gosc_ext.run_llm_main
```

## Reproducibility notes

- The main comparison is the fourth of its kind. Earlier comparisons led to changes of the
  method and of the baselines, each developed on separate seeds. The scheduler was not
  changed after the fourth. The earlier final results are included (`delay_final`,
  `v_final`, `s_final`).
- Seeds: tuning 20001000-20001199 (GOSC, MAPPO) and 0-99 with 12000-12099 (other
  baselines); main comparison 21000000-21000399; mission objective 14000-14099; unseen
  conditions 22000000-22000099; dispatch 700001-700009.
- Seeds 14000-14099 never served to choose a price, but earlier versions of GOSC had been
  evaluated on them.
- For a given seed, every scheme sees the same survivors and launch positions (common
  random numbers).
- With default settings, `gosc_ext/sim.py` reproduces the base simulator exactly
  (`tests_ext/test_ext.py`).
- The comments call the first evaluation, in `gosc/`, `experiments/` and `results/`, "the
  journal" simulator and results.

## License

Non-commercial use only. The code and results are available under the
[PolyForm Noncommercial License 1.0.0](LICENSE), which permits research, teaching and
personal use. For commercial use, please contact the authors.

## Citation

If you use this code, please cite the paper (the reference will be updated on
publication):

```bibtex
@article{rezazadeh2026gosc,
  author  = {F. Rezazadeh and H. Chergui and L. Liu and M. Debbah},
  title   = {Resource-Efficient Semantic Communication for Heterogeneous Agentic Teams},
  journal = {submitted for publication},
  year    = {2026}
}
```
