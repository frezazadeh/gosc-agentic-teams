"""Train the SchedNet weight generator (sota.py) on the mission metric, without any cost of
communication, as in the original.  Same budget, seeds (20000+), critic size and checkpoint rule
(calibration seeds 1000-1019) as the MAPPO gate of train_learned.py; k and m are drawn per mission
from KM and are inputs of the network.

    python -m gosc_ext.train_schednet --task search --seed 0 --iters 600 --workers 3
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from . import schemes as _S
from .run import HEADLINE, SETTINGS
from .sim import ExtSimulation
from .sota import KM, N_SCH, ROOT, SchedNet
from .train_learned import EVAL_EVERY, HP, SCALE, export

KMAX, EVAL_KM = 10, ((1, 1), (1, 4), (2, 2))
N_G = 2 * N_SCH + 3


def rollout(a):
    st, (k, m), seed, path, explore = a
    _S.EXT_SCHEMES["_trs"] = lambda c, ch: SchedNet(c, ch, path, explore)
    sim = ExtSimulation(SETTINGS[st].with_(sem_interval=k + 100 * m), "_trs", seed)
    out = sim.run()
    task = st.split("-")[0]
    obj = out["completion_time"] if task == "search" else 8 * (1 - out["saved_fraction"])
    if not explore:
        return st, (k, m), obj
    s = np.array(sim.scheme.slots, float)
    T = len(s)
    if task == "search":
        r = np.full(T, -1.0)
        r[-1] -= out["completion_time"] - T
    else:
        r = np.r_[s[1:, 3], len(sim.rescue_done)] - s[:, 3]
        r[-1] += 8 * out["saved_fraction"] - len(sim.rescue_done)
    assert abs(-r.sum() - obj + (8 if task == "rescue" else 0)) < 1e-6
    G, d = np.zeros((T, N_G), np.float32), sim.scheme.dec
    for i, X, _, _ in d:
        G[i, :N_SCH], G[i, N_SCH:2 * N_SCH] = X.sum(0) / 10.0, X.max(0)
    G[:, -3], G[:, -2], G[:, -1] = s[:, 0] / 200.0, s[:, 2] / 8.0, s[:, 3] / 8.0
    G[:, 2 * N_SCH - 3], G[:, 2 * N_SCH - 2] = k / 3.0, np.log2(m) / 3.0
    n = len(d)
    obs, pick = np.zeros((n, KMAX, N_SCH), np.float32), np.full((n, 3), -1)
    for q, (_, X, p, _) in enumerate(d):
        obs[q, :len(X)], pick[q, :len(p)] = X, p
    return dict(G=G, r=(SCALE[task] * r).astype(np.float32), obs=obs, pick=pick, logp=np.array([x[3] for x in d], np.float32),
                slot=np.array([x[0] for x in d], int), obj=obj)


def logp_ent(actor, obs, pick):
    """Log-probability of drawing the agents `pick` in this order, and entropy of the first draw."""
    import torch
    free = obs[:, :, -1] > 0                                  # the constant input marks real agents
    w = actor(obs).squeeze(-1)
    lp, ent = torch.zeros(len(obs)), None
    for j in range(pick.shape[1]):
        ls = torch.log_softmax(w.masked_fill(~free, -1e9), 1)
        if ent is None:
            ent = -(ls.exp() * ls.masked_fill(~free, 0.0)).sum(1)
        on = pick[:, j] >= 0
        i = pick[:, j].clamp(min=0)
        lp = lp + torch.where(on, ls.gather(1, i[:, None]).squeeze(1), torch.zeros(()))
        free = free & ~(torch.nn.functional.one_hot(i, KMAX).bool() & on[:, None])
        free = torch.where(free.any(1, keepdim=True), free, torch.ones_like(free))
    return lp, ent


def update(actor, critic, opt, eps, ent):
    import torch
    g, lam, advs, rets = HP["gamma"], HP["lam"], [], []
    with torch.no_grad():
        for e in eps:
            v = critic(torch.as_tensor(e["G"])).squeeze(-1).numpy()
            adv, last = np.zeros(len(v), np.float32), 0.0
            for t in reversed(range(len(v))):
                last = e["r"][t] + g * (v[t + 1] if t + 1 < len(v) else 0.0) - v[t] + g * lam * last
                adv[t] = last
            advs.append(adv)
            rets.append(adv + v)
    G, R = (torch.as_tensor(np.concatenate(x)) for x in ([e["G"] for e in eps], rets))
    obs, pick, lp0 = (torch.as_tensor(np.concatenate([e[k] for e in eps])) for k in ("obs", "pick", "logp"))
    A = np.concatenate([a[e["slot"]] for a, e in zip(advs, eps)])
    A = torch.as_tensor((A - A.mean()) / (A.std() + 1e-8))
    H = []
    for _ in range(HP["epochs"]):
        perm = torch.randperm(len(obs))
        for i in range(0, len(obs), 512):
            j = perm[i:i + 512]
            lp, en = logp_ent(actor, obs[j], pick[j])
            q = torch.exp(lp - lp0[j])
            pg = -torch.min(q * A[j], q.clamp(1 - HP["clip"], 1 + HP["clip"]) * A[j]).mean()
            k = torch.randint(0, len(G), (HP["minibatch"],))
            vl = ((critic(G[k]).squeeze(-1) - R[k]) ** 2).mean()
            opt.zero_grad()
            (pg - ent * en.mean() + HP["vcoef"] * vl).backward()
            torch.nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], 0.5)
            opt.step()
            H.append((en.mean().item(), vl.item()))
    return np.mean(H, 0)


def main():
    import torch
    import torch.nn as nn
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng([a.seed, 98])
    sets = [s for s in HEADLINE if s.startswith(a.task)]
    h, hc = HP["hidden"], HP["critic_hidden"]
    actor = nn.Sequential(nn.Linear(N_SCH, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))
    critic = nn.Sequential(nn.Linear(N_G, hc), nn.Tanh(), nn.Linear(hc, hc), nn.Tanh(), nn.Linear(hc, 1))
    nn.init.zeros_(actor[-1].weight)
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=HP["lr"])
    tag = f"schednet_{a.task}_s{a.seed}"
    cur, best, base, t0 = os.path.join(ROOT, tag + "_current.npz"), np.inf, None, time.time()
    with Pool(a.workers) as pool, open(os.path.join(ROOT, tag + "_log.jsonl"), "w") as log:
        for it in range(a.iters + 1):
            export(actor, cur)
            rec = {"iter": it, "missions": it * HP["episodes"]}
            if it % EVAL_EVERY == 0 or it == a.iters:
                D = {}
                for st, km, o in pool.imap_unordered(rollout, [(s, km, q, cur, False) for q in range(1000, 1020) for s in sets for km in EVAL_KM], 2):
                    D.setdefault((st, km), []).append(o)
                D = {k: float(np.mean(v)) for k, v in D.items()}
                base = base or D
                rec["score"] = float(np.mean([D[k] / base[k] for k in D]))
                rec["eval"] = {f"{k[0]}/{k[1]}": round(v, 2) for k, v in D.items()}
                if rec["score"] < best:
                    best = rec["score"]
                    export(actor, os.path.join(ROOT, tag + "_best.npz"))
                print(tag, it, f"score {rec['score']:.3f} best {best:.3f} {time.time() - t0:.0f}s", flush=True)
            if it < a.iters:
                f = 1 - it / a.iters
                opt.param_groups[0]["lr"] = HP["lr"] * max(f, 0.1)
                jobs = [(sets[i % len(sets)], KM[int(rng.integers(len(KM)))], int(rng.integers(20000, 10 ** 7)), cur, True) for i in range(HP["episodes"])]
                eps = [e for e in pool.map(rollout, jobs, chunksize=2) if len(e["slot"])]
                rec["entropy"], rec["vloss"] = map(float, update(actor, critic, opt, eps, HP["ent"] * f))
            log.write(json.dumps(rec) + "\n")
            log.flush()


if __name__ == "__main__":
    main()
