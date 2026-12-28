"""One-slot dispatch experiment using the SchedNet-Top(1) architecture and updates.

Independent reimplementation of Kim et al. (ICLR 2019, Sections 3.2-3.3).
Three separate actors. V and Q share a state encoder. Terminal transition,
so both TD targets equal the observed reward. Fresh on-policy batches for
the actor critic, noisy continuous actions for the deterministic policy
gradient. Straight-through rounding to binary16 during training.
Reproduce with python3 gosc_ext/dispatch_schednet.py (requires NumPy).
"""
from pathlib import Path
import json
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results_r2" / "dispatch"
N, STEPS, BATCH = 3, 2000, 128


def sample(rng, size):
    # Every scout must choose the sector observed by its predecessor.
    bit = rng.integers(2, size=(N, size))
    confidence = rng.uniform(.5, 1., size=bit.shape)
    success = rng.uniform(.1, .95, size=bit.shape)
    truth = bit ^ (rng.random(bit.shape) > confidence)
    delivered = rng.random(bit.shape) < success
    obs = np.stack((2 * bit - 1, 4 * confidence - 3, 2 * success - 1), -1)
    return obs, np.roll(truth, 1, axis=0), delivered


def quantize(x):
    return x.astype(np.float16).astype(np.float32)


def radio(weight, message, delivered):
    # Identical requests (3 x 16 bits), a single 16-bit packet at rate 1,
    # same sender-specific fading and free grant/broadcast for both methods.
    idx = quantize(weight).argmax(0)
    mask = (np.arange(N)[:, None] == idx) & delivered
    return mask, quantize(message) * mask


def gosc(batch):
    x, truth, delivered = batch
    confidence = (x[..., 1] + 3) / 4
    success = (x[..., 2] + 1) / 2
    mask, msg = radio((confidence - .5) * success, x[..., 0] * confidence, delivered)
    got = np.roll(mask, 1, axis=0)
    correct = (np.roll(msg, 1, axis=0) > 0) == truth
    # Integrate out the fair coin used in the absence of a message.
    return np.where(got, correct, .5).mean(0)


class Layer:
    """One linear layer, optionally with separate parameters per agent."""
    def __init__(self, rng, n, m, per_agent=False):
        shape = (N, n, m) if per_agent else (n, m)
        self.w = rng.normal(0, (2 / (n + m)) ** .5, shape)
        self.b = np.zeros(shape[:-2] + (1, m))
        self.params = [self.w, self.b]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]

    def __call__(self, x):
        self.x = x
        return x @ self.w + self.b

    def back(self, d):
        self.grads = [self.x.swapaxes(-1, -2) @ d, d.sum(axis=-2, keepdims=True)]
        return d @ self.w.swapaxes(-1, -2)

    def update(self, t, lr):
        for p, g, m, v in zip(self.params, self.grads, self.m, self.v):
            m *= .9
            m += .1 * g
            v *= .999
            v += .001 * g * g
            p -= lr * (m / (1 - .9**t)) / (np.sqrt(v / (1 - .999**t)) + 1e-8)


class Network:
    def __init__(self, rng, n, h, m, per_agent=False):
        self.a, self.b = Layer(rng, n, h, per_agent), Layer(rng, h, m, per_agent)

    def __call__(self, x):
        self.h = np.tanh(self.a(x))
        return self.b(self.h)

    def back(self, d):
        return self.a.back((1 - self.h**2) * self.b.back(d))


class SchedNet:
    def __init__(self, rng):
        self.enc = Network(rng, 3, 16, 1, True)
        self.wg = Network(rng, 3, 16, 1, True)
        self.actor = Network(rng, 3 + 2*N, 24, 1, True)
        self.state = Layer(rng, 3*N, 32)
        self.value = Network(rng, 32, 24, 1)
        self.q = Network(rng, 32 + N, 48, 1)
        self.policy = [layer for net in (self.enc, self.wg, self.actor) for layer in (net.a, net.b)]

    def forward(self, batch, noise=0):
        x, truth, delivered = batch
        self.mu = np.tanh(self.wg(x)[..., 0])
        self.msg = np.tanh(self.enc(x)[..., 0])
        self.w = self.mu + noise
        self.mask, m = radio(self.w, self.msg, delivered)
        common = np.concatenate((self.mask.T, m.T), axis=1)
        u = np.concatenate((x, np.broadcast_to(common, (N, *common.shape))), axis=2)
        return .5 + .5 * np.tanh(self.actor(u)[..., 0] / 2)

    def scores(self, batch):
        return ((self.forward(batch) > .5) == batch[1]).mean(0)

    def train(self, rng, t):
        batch = sample(rng, BATCH)
        p = self.forward(batch, rng.normal(0, .35 * (1 - .8*t/STEPS), (N, BATCH)))
        action = rng.random(p.shape) < p
        r = (action == batch[1]).mean(0)[:, None]
        h = np.tanh(self.state(batch[0].transpose(1, 0, 2).reshape(BATCH, -1)))
        advantage = r - self.value(h)
        # Deterministic policy gradient of Q(s, mu) w.r.t. each local weight.
        self.q(np.concatenate((h, self.mu.T), axis=1))
        dw = self.q.back(-np.ones_like(r) / BATCH)[:, -N:].T
        self.wg.back((dw * (1 - self.mu**2))[..., None])
        # Joint action log probability, backpropagated through delivered encoders.
        d = self.actor.back(((p - action) * advantage.T / BATCH)[..., None])
        dm = d[..., -N:].sum(0).T * self.mask
        self.enc.back((dm * (1 - self.msg**2))[..., None])
        error = self.q(np.concatenate((h, self.w.T), axis=1)) - r
        dh = self.q.back(error / BATCH)[:, :-N] + self.value.back(-advantage / BATCH)
        self.state.back(dh * (1 - h**2))
        for layer in self.policy:
            layer.update(t, .001 if layer in (self.wg.a, self.wg.b) else .003)
        for layer in (self.state, self.q.a, self.q.b, self.value.a, self.value.b):
            layer.update(t, .002)


def main():
    OUT.mkdir(exist_ok=True)
    valid = sample(np.random.default_rng(600101), 4096)
    test = sample(np.random.default_rng(600102), 20000)
    base = gosc(test)
    rows = []
    for seed in range(5):
        rng = np.random.default_rng(600000 + seed)
        model = SchedNet(rng)
        path = OUT / f"policy_{seed}.npz"
        params = [p for layer in model.policy for p in layer.params]
        if not path.exists():
            best = -1
            for t in range(1, STEPS+1):
                model.train(rng, t)
                if t % 200 == 0:
                    score = model.scores(valid).mean()
                    print(seed, t, score, flush=True)
                    if score > best:
                        best, step = score, t
                        weights = [p.copy() for p in params]
            np.savez(path, *weights, step=step)
        with np.load(path) as z:
            for i, p in enumerate(params):
                p[:] = z[f"arr_{i}"]
            step = int(z["step"])
        learned = model.scores(test)
        delta = base - learned
        # Simultaneous normal CIs across five paired comparisons, 99% each.
        half = 2.575829 * delta.std(ddof=1) / np.sqrt(delta.size)
        rows.append(dict(seed=seed, step=step, validation=model.scores(valid).mean(),
                         schednet=learned.mean(), gosc=base.mean(), gap=delta.mean(),
                         ci=[delta.mean()-half, delta.mean()+half]))
        np.savez_compressed(OUT / f"scores_{seed}.npz", gosc=base, schednet=learned)
    print(json.dumps(rows, indent=2))
    (OUT / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
