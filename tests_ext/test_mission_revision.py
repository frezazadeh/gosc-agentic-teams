"""Numerical cross-checks for the mission bound, communication and inference."""
import itertools
import unittest

import numpy as np

from gosc.schemes import Group, Option, lagrangian_select
from gosc_ext import dispatch_schednet as sn
from gosc_ext import report_objective_ranks as stats


class MissionRevision(unittest.TestCase):
    def test_threshold_endpoint_and_fill(self):
        # The lower endpoint can switch to silence under a downward value error.
        x = .5
        self.assertTrue(lagrangian_select([Group("A", [Option(1, 1, 1, 1.)])], 1, x))
        self.assertFalse(lagrangian_select([Group("A", [Option(1, 1, 1, x)])], 1, x))
        # Unused capacity after filling is not a certificate of optimality.
        gs = [Group("A", [Option(1, 3, 3, 6.)]), Group("B", [Option(1, 4, 4, 7.)])]
        chosen = lagrangian_select(gs, 5, .1)
        self.assertEqual(sum(o.symbols for g,o in chosen), 3)
        self.assertLess(sum(o.value-.1*o.symbols for g,o in chosen), 7.-.4)

    def test_finite_horizon_bound(self):
        # Random finite-state teams with interacting rewards and one omitted action.
        # Compare backward optimal costs with a forward GOSC visitation calculation.
        rng = np.random.default_rng(411)
        states, horizon = 4, 5
        menu = np.array(list(itertools.product([0, 1], repeat=2)))
        for _ in range(50):
            stage = rng.normal(size=(horizon, states, 5))
            transition = rng.dirichlet(np.ones(states), size=stage.shape)
            terminal = rng.random(states)
            v = terminal.copy()
            gaps, gains = [], []
            for t in reversed(range(horizon)):
                q = stage[t] + transition[t] @ v
                v = q.min(axis=1)
                f = q[:, :1] - q
                u = rng.normal(size=(states, 2)) @ menu.T
                a = u.argmax(axis=1)  # independent senders, one fitting option each
                b = f.max(1) - f[:, :4].max(1)
                e = np.ptp(f[:, :4] - u, axis=1)
                gaps.append(b + e)
                gains.append(a)
            dist = np.ones(states)/states
            optimal, actual, bound = dist @ v, 0., 0.
            for t, (a, gap) in enumerate(zip(reversed(gains), reversed(gaps))):
                actual += dist @ stage[t, np.arange(states), a]
                bound += dist @ gap
                dist = dist @ transition[t, np.arange(states), a]
            self.assertLessEqual(actual + dist @ terminal - optimal, bound + 1e-10)

    def test_radio_and_value(self):
        batch = sn.sample(np.random.default_rng(28), 50000)
        x, truth, delivered = batch
        mask, msg = sn.radio(x[..., 2], x[..., 0], delivered)
        self.assertTrue(np.all(mask.sum(0) <= 1))
        self.assertTrue(np.all(msg[~mask] == 0))
        p, q = (x[..., 2]+1)/2, (x[..., 1]+3)/4
        expected = .5 + np.max(p * (q-.5), axis=0).mean()/3
        self.assertAlmostEqual(sn.gosc(batch).mean(), expected, delta=.002)
        self.assertTrue(np.all(sn.gosc((x, truth, np.zeros_like(delivered))) == .5))

    def test_actor_and_critic_derivatives(self):
        rng = np.random.default_rng(2)
        for separate in (True, False):
            net = sn.Network(rng, 3, 4, 2, separate)
            shape = (3, 5, 3) if separate else (5, 3)
            x, dx = rng.normal(size=shape), rng.normal(size=shape)
            y = rng.normal(size=net(x).shape)
            analytic = (dx * net.back(y)).sum()
            numeric = ((net(x + 1e-6*dx) - net(x - 1e-6*dx))*y).sum() / 2e-6
            self.assertAlmostEqual(analytic, numeric, places=7)

    def test_all_learned_modules_update(self):
        rng = np.random.default_rng(126)
        model = sn.SchedNet(rng)
        params = [l.w for l in model.policy] + [model.state.w, model.value.b.w, model.q.b.w]
        before = [w.copy() for w in params]
        model.train(rng, 1)
        for old, new in zip(before, params):
            self.assertTrue(np.isfinite(new).all())
            self.assertFalse(np.array_equal(old, new))

    def test_rank_bounds(self):
        rng = np.random.default_rng(121)
        x = rng.normal(size=(100, 4, 3)) + np.array([3., 0., 6.])
        boot = (rng.multinomial(100, np.full(100,.01), 1000) @ x.reshape(100,-1) / 100).reshape(-1,4,3)
        lo, hi, _ = stats.rank_bounds(x, boot)
        np.testing.assert_equal(lo, [2,1,3])
        np.testing.assert_equal(hi, [2,1,3])
        # Tied population contrast estimates must not force an ordering.
        lo, hi, _ = stats.rank_bounds(x-x.mean(0), boot-x.mean(0))
        np.testing.assert_equal(lo, [1,1,1])
        np.testing.assert_equal(hi, [3,3,3])


if __name__ == "__main__":
    unittest.main()
