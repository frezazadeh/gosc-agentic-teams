"""Learned scheduler: budget, greedy = send-all when told so, reward equals the objective."""
import numpy as np
import pytest
from gosc_ext import train_learned as T
from gosc_ext.learned import N_OBS


def policy(path, bias):
    np.savez(path, w0=np.zeros((N_OBS, 64), np.float32), w1=np.zeros(64, np.float32), w2=np.zeros((64, 64), np.float32),
             w3=np.zeros(64, np.float32), w4=np.zeros((64, 4), np.float32), w5=np.array(bias, np.float32))
    return str(path)


@pytest.mark.parametrize("st,w", (("search-W100", 1e-3), ("rescue-W50", 1e-4)))
def test_rollout(tmp_path, st, w):
    p = policy(tmp_path / "a.npz", [0, 0, 0, 1])
    e = T.rollout((st, w, 20001, p, True))              # asserts reward = objective inside
    assert e["mask"][np.arange(len(e["act"])), e["act"]].all()       # no impossible action
    assert np.isfinite(e["obs"]).all() and e["obs"].shape[1] == N_OBS
    eager = T.rollout((st, 0.0, 20001, policy(tmp_path / "b.npz", [0, 0, 0, 9]), False))[2]
    silent = T.rollout((st, 0.0, 20001, policy(tmp_path / "c.npz", [9, 0, 0, 0]), False))[2]
    assert eager < silent
