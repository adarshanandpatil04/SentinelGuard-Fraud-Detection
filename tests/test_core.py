import numpy as np
from sentinel.core import make_data, train, score, psi, FIELDS

def test_train_score_and_drift(tmp_path):
    bundle = train(make_data(20000), tmp_path / "m.joblib")
    assert bundle["metrics"]["recall"] > 0.8
    assert bundle["metrics"]["false_positive_rate"] < 0.06
    txn = make_data(10)[FIELDS].iloc[0].to_dict()
    result = score(bundle, txn)
    assert 0 <= result["fraud_probability"] <= 1 and len(result["reasons"]) == 5
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 0.01 < psi(x, x + 2)
