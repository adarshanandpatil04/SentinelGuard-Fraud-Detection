import numpy as np
from sentinel.advanced import agents, ring_scores, federated, OnlineModel

def test_upgrades():
    txn = {"amount": 20000, "merchant_category": "crypto", "device_risk": .9, "ip_risk": .9, "type": "transfer"}
    assert set(agents(txn, [{"type": "transfer"}] * 4)) == {"transaction", "identity", "mule"}
    s = ring_scores([("a", "d1"), ("b", "d1"), ("c", "d2")], {"a"})
    assert s["b"] > s["c"] == 0
    r = np.random.default_rng(0); X = r.normal(size=(2000, 2)); y = (X[:, 0] > 1).astype(int)
    w = federated([(X[:1000], y[:1000]), (X[1000:], y[1000:])])
    assert (((X @ w[:2] + w[2]) > 0).astype(int) == y).mean() > .9
    m = OnlineModel()
    for row, label in zip(X[:500], y[:500]): m.learn(row, label)
    assert m.predict([3, 0]) > m.predict([-3, 0])
