"""SOTA upgrades: specialist agents, fraud rings, federated learning, online learning, cheque review."""
import json, numpy as np
from sklearn.linear_model import SGDClassifier

def agents(txn, history=()):
    """Rule-based specialists (not LLM agents). history: earlier transactions of the same account."""
    found = {"transaction": [], "identity": [], "mule": []}
    if txn["amount"] > 10000: found["transaction"].append("very high amount")
    if txn["merchant_category"] == "crypto": found["transaction"].append("crypto merchant")
    if txn["device_risk"] > .7 and txn["ip_risk"] > .7: found["identity"].append("risky device and IP")
    recent = list(history)[-10:]
    if txn["type"] == "transfer" and sum(h["type"] == "transfer" for h in recent) >= 4:
        found["mule"].append("repeated transfers")
    return {k: v for k, v in found.items() if v}

def ring_scores(edges, known_fraud, rounds=3):
    """Graph propagation over account-device/payee links (a NumPy baseline, not a trained GNN)."""
    nodes = sorted({n for e in edges for n in e}); at = {n: i for i, n in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)))
    for a, b in edges: A[at[a], at[b]] = A[at[b], at[a]] = 1
    A /= np.maximum(A.sum(1, keepdims=True), 1)
    seed = np.array([float(n in known_fraud) for n in nodes]); h = seed
    for _ in range(rounds): h = np.maximum(seed, .8 * A @ h)
    return dict(zip(nodes, h.round(4).tolist()))

def federated(parts, rounds=20, lr=.5):
    """FedAvg logistic regression: institutions share weights, never rows. Inputs should be scaled."""
    w = np.zeros(parts[0][0].shape[1] + 1)
    for _ in range(rounds):
        local = []
        for X, y in parts:
            Z = np.c_[X, np.ones(len(X))]; v = w.copy()
            weight = np.where(y == 1, (y == 0).sum() / max(y.sum(), 1), 1.0)
            for _ in range(5):
                p = 1 / (1 + np.exp(-np.clip(Z @ v, -30, 30)))
                v -= lr * Z.T @ (weight * (p - y)) / weight.sum()
            local.append(v)
        w = np.average(local, axis=0, weights=[len(y) for _, y in parts])
    return w

class OnlineModel:
    """Learns from analyst feedback: River if installed, otherwise scikit-learn SGD."""
    def __init__(self):
        try:
            from river import linear_model, preprocessing
            self.river = preprocessing.StandardScaler() | linear_model.LogisticRegression()
        except ImportError:
            self.river, self.sgd = None, SGDClassifier(loss="log_loss", random_state=0)
    def learn(self, x, y):
        if self.river: self.river.learn_one(dict(enumerate(x)), bool(y))
        else: self.sgd.partial_fit([x], [y], classes=[0, 1])
    def predict(self, x):
        if self.river: return self.river.predict_proba_one(dict(enumerate(x))).get(True, 0.0)
        return float(self.sgd.predict_proba([x])[0, 1])

def check_cheque(image_bytes, model_id, image_format="jpeg"):
    """Vision review through AWS Bedrock. Needs AWS credentials and model access; output needs human review."""
    import boto3
    reply = boto3.client("bedrock-runtime").converse(modelId=model_id, messages=[{"role": "user", "content": [
        {"image": {"format": image_format, "source": {"bytes": image_bytes}}},
        {"text": "List visible signs of cheque tampering. Do not decide that fraud occurred."}]}])
    return reply["output"]["message"]["content"][0]["text"]
