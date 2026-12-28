"""Train the learned scheduler (learned.py) with MAPPO on the mission objective (3).

One policy per task over its three headline settings; the price w of a channel use is drawn
log-uniformly per mission and observed by the actor.  Training seeds 20000+ (never evaluated).
Every EVAL_EVERY iterations the greedy policy is scored on calibration seeds 1000-1019, three
settings x three prices; the checkpoint with the lowest mean relative objective is kept.
Hyper-parameters: defaults of Yu et al. (2022), except gamma = 0.995 (missions last ~100 slots)
and a linearly decreasing learning rate and entropy bonus.

    python -m gosc_ext.train_learned --task search --seed 0 --iters 600 --workers 4
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from .learned import LearnedGate, N_ACT, N_OBS, ROOT, WRANGE
from .run import HEADLINE, SETTINGS
from .sim import ExtSimulation
from . import schemes as _S

HP = dict(lr=5e-4, clip=0.2, epochs=5, minibatch=2048, gamma=0.995, lam=0.95, ent=0.01,
          vcoef=0.5, hidden=64, critic_hidden=128, episodes=48)
EVAL_EVERY = 25
SCALE = {"search": 0.02, "rescue": 1.0}          # reward units: slots / survivors


def rollout(a):
    st, w, seed, path, explore = a
    _S.EXT_SCHEMES["_train"] = lambda c, ch: LearnedGate(c, ch, path, explore)
    sim = ExtSimulation(SETTINGS[st].with_(energy_price=w), "_train", seed)
    out = sim.run()
    task = st.split("-")[0]
    nt = out["completion_time"] if task == "search" else 8 * (1 - out["saved_fraction"])
    obj = nt + w * out["symbols"]
    if not explore:
        return st, w, obj
    s = np.array(sim.scheme.slots, float)                 # t, uses, located, rescued
    T = len(s)
    if task == "search":
        r = -1.0 - w * s[:, 1]
        r[-1] -= out["completion_time"] - T               # all slots are counted
    else:
        n = np.r_[s[1:, 3], len(sim.rescue_done)]
        r = (n - s[:, 3]) - w * s[:, 1]
        r[-1] += 8 * out["saved_fraction"] - len(sim.rescue_done)
    assert abs(-r.sum() - obj + (8 if task == "rescue" else 0)) < 1e-6
    d = sim.scheme.dec
    X = np.stack([q[1] for q in d])
    sl = np.array([q[0] for q in d])
    G = np.zeros((T, 2 * N_OBS + 3), np.float32)          # critic: mean and max over deciding agents
    for i in range(T):
        x = X[sl == i]
        if len(x):
            G[i, :N_OBS], G[i, N_OBS:2 * N_OBS] = x.sum(0) / 10.0, x.max(0)
    G[:, -3], G[:, -2], G[:, -1] = s[:, 0] / 200.0, s[:, 2] / 8.0, s[:, 3] / 8.0
    G[:, 2 * N_OBS - 1] = X[0, -1]                        # the price, also in slots without decisions
    return dict(G=G, r=(SCALE[task] * r).astype(np.float32), obs=X, act=np.array([q[2] for q in d]),
                logp=np.array([q[3] for q in d], np.float32), mask=np.stack([q[4] for q in d]), slot=sl, obj=obj)


def export(actor, path):
    ws = []
    for k in (0, 2, 4):
        ws += [actor[k].weight.detach().numpy().T.astype(np.float32), actor[k].bias.detach().numpy().astype(np.float32)]
    np.savez(path, **{f"w{i}": w for i, w in enumerate(ws)})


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
    obs, act, lp0, mask = (torch.as_tensor(np.concatenate([e[k] for e in eps])) for k in ("obs", "act", "logp", "mask"))
    A = np.concatenate([a[e["slot"]] for a, e in zip(advs, eps)])
    A = torch.as_tensor((A - A.mean()) / (A.std() + 1e-8))
    H = []
    for _ in range(HP["epochs"]):
        perm = torch.randperm(len(obs))
        for i in range(0, len(obs), HP["minibatch"]):
            j = perm[i:i + HP["minibatch"]]
            dist = torch.distributions.Categorical(logits=actor(obs[j]).masked_fill(~mask[j], -1e9))
            q = torch.exp(dist.log_prob(act[j]) - lp0[j])
            pg = -torch.min(q * A[j], q.clamp(1 - HP["clip"], 1 + HP["clip"]) * A[j]).mean()
            k = torch.randint(0, len(G), (HP["minibatch"],))
            vl = ((critic(G[k]).squeeze(-1) - R[k]) ** 2).mean()
            loss = pg - ent * dist.entropy().mean() + HP["vcoef"] * vl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], 0.5)
            opt.step()
            H.append((dist.entropy().mean().item(), vl.item()))
    return np.mean(H, 0)


def main():
    import torch
    import torch.nn as nn
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng([a.seed, 99])
    os.makedirs(ROOT, exist_ok=True)
    sets = [s for s in HEADLINE if s.startswith(a.task)]
    lo, hi = np.log(WRANGE[a.task])
    ews = np.exp(np.linspace(lo, hi, 5))[1:4]
    h, hc = HP["hidden"], HP["critic_hidden"]
    actor = nn.Sequential(nn.Linear(N_OBS, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, N_ACT))
    critic = nn.Sequential(nn.Linear(2 * N_OBS + 3, hc), nn.Tanh(), nn.Linear(hc, hc), nn.Tanh(), nn.Linear(hc, 1))
    nn.init.zeros_(actor[-1].weight)
    nn.init.zeros_(actor[-1].bias)
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=HP["lr"])
    tag = f"{a.task}_s{a.seed}"
    cur, best = os.path.join(ROOT, tag + "_current.npz"), np.inf
    base, t0 = None, time.time()
    with Pool(a.workers) as pool, open(os.path.join(ROOT, tag + "_log.jsonl"), "w") as log:
        for it in range(a.iters + 1):
            export(actor, cur)
            rec = {"iter": it, "missions": it * HP["episodes"]}
            if it % EVAL_EVERY == 0 or it == a.iters:
                D = {}
                for st, w, o in pool.imap_unordered(rollout, [(s, w, q, cur, False) for q in range(1000, 1020) for s in sets for w in ews], 2):
                    D.setdefault((st, round(float(np.log10(w)), 2)), []).append(o)
                D = {k: float(np.mean(v)) for k, v in D.items()}
                base = base or D
                rec["score"] = float(np.mean([D[k] / base[k] for k in D]))
                rec["eval"] = {f"{k[0]}/{k[1]}": round(v, 2) for k, v in D.items()}
                if rec["score"] < best:
                    best = rec["score"]
                    export(actor, os.path.join(ROOT, tag + "_best.npz"))
                print(tag, it, f"score {rec['score']:.3f} best {best:.3f} {rec['eval']} {time.time() - t0:.0f}s", flush=True)
            if it < a.iters:
                f = 1 - it / a.iters
                opt.param_groups[0]["lr"] = HP["lr"] * max(f, 0.1)
                jobs = [(sets[i % len(sets)], float(np.exp(rng.uniform(lo, hi))), int(rng.integers(20000, 10 ** 7)), cur, True)
                        for i in range(HP["episodes"])]
                eps = pool.map(rollout, jobs, chunksize=2)
                rec["entropy"], rec["vloss"] = map(float, update(actor, critic, opt, eps, HP["ent"] * f))
            log.write(json.dumps(rec) + "\n")
            log.flush()


if __name__ == "__main__":
    main()
