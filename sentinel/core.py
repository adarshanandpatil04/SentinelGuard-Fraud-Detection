"""Data, features, training, scoring and drift for SentinelGuard."""
import time, joblib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import average_precision_score, roc_auc_score

TYPES = ["purchase", "transfer", "withdrawal", "online"]
MERCHANTS = ["grocery", "electronics", "travel", "gaming", "crypto", "fuel"]
COUNTRIES = ["IN", "US", "GB", "AE", "NG", "RU"]
NUM = ["amount", "hour", "device_risk", "ip_risk"]
FIELDS = ["amount", "timestamp", "type", "merchant_category", "country", "device_risk", "ip_risk"]
MODEL = Path("models/model.joblib")

def make_data(n=60000, seed=42):
    """SYNTHETIC transactions with about 1% fraud."""
    r = np.random.default_rng(seed)
    y = (r.random(n) < 0.01).astype(int)
    pick = lambda values, fraud_p: np.where(y == 1, r.choice(values, n, p=fraud_p), r.choice(values, n))
    hours = np.where((y == 1) & (r.random(n) < .6), r.integers(0, 5, n), r.integers(0, 24, n))
    return pd.DataFrame({
        "amount": np.round(r.lognormal(6.5 + 1.1 * y, 1.0), 2),
        "timestamp": pd.Timestamp("2026-01-01") + pd.to_timedelta(r.integers(0, 300, n) * 24 + hours, unit="h"),
        "type": pick(TYPES, [.15, .35, .1, .4]),
        "merchant_category": pick(MERCHANTS, [.05, .2, .1, .2, .4, .05]),
        "country": pick(COUNTRIES, [.15, .1, .1, .1, .3, .25]),
        "device_risk": np.where(y == 1, r.beta(5, 2, n), r.beta(2, 6, n)),
        "ip_risk": np.where(y == 1, r.beta(5, 2, n), r.beta(2, 6, n)),
        "is_fraud": y})

def features(df):
    X = pd.DataFrame({"amount": np.log1p(df["amount"].astype(float)),
                      "hour": pd.to_datetime(df["timestamp"]).dt.hour,
                      "device_risk": df["device_risk"].astype(float),
                      "ip_risk": df["ip_risk"].astype(float)}, index=df.index)
    for col, values in (("type", TYPES), ("merchant_category", MERCHANTS), ("country", COUNTRIES)):
        for v in values:
            X[f"{col}={v}"] = (df[col] == v).astype(int)
    return X

def smote(X, y, ratio=0.1, k=5, seed=0):
    """Small SMOTE: interpolate between fraud rows and their neighbours (training data only)."""
    r = np.random.default_rng(seed); m = X[y == 1]
    need = int(ratio * (y == 0).sum()) - len(m)
    if need <= 0: return X, y
    near = np.argsort(((m[:, None] - m[None]) ** 2).sum(2), axis=1)[:, 1:k + 1]
    i = r.integers(0, len(m), need); j = near[i, r.integers(0, near.shape[1], need)]
    new = m[i] + r.random((need, 1)) * (m[j] - m[i])
    return np.vstack([X, new]), np.concatenate([y, np.ones(need, int)])

def best_threshold(y, p, fn_cost=50.0, fp_cost=1.0, max_fpr=0.05):
    """Cheapest threshold whose false-positive rate stays within the limit."""
    best = (np.inf, 0.5)
    for t in np.unique(np.quantile(p, np.linspace(0.5, 0.9995, 400))):
        hit = p >= t
        fp, fn = (hit & (y == 0)).sum(), (~hit & (y == 1)).sum()
        if fp / (y == 0).sum() <= max_fpr and fn * fn_cost + fp * fp_cost < best[0]:
            best = (fn * fn_cost + fp * fp_cost, float(t))
    return best[1]

def tune(model, X, y):
    """Grid search. SMOTE rows make these CV scores optimistic; final choice uses untouched validation data."""
    search = GridSearchCV(model, {"max_depth": [3, 5], "learning_rate": [.05, .1]}, scoring="average_precision", cv=3)
    return search.fit(X, y).best_estimator_

def train(df=None, path=MODEL):
    df = make_data() if df is None else df
    X, y = features(df), df["is_fraud"].to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=1)
    Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=.25, stratify=ytr, random_state=1)
    scaler = StandardScaler().fit(Xtr)
    A, B = smote(scaler.transform(Xtr), ytr)
    models = {"logistic_regression": LogisticRegression(max_iter=1000),
              "random_forest": RandomForestClassifier(150, max_depth=12, n_jobs=1, random_state=1)}
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = tune(XGBClassifier(n_estimators=200), A, B)
    except ImportError:
        models["hist_gradient_boosting"] = tune(HistGradientBoostingClassifier(random_state=1), A, B)
    scores = {}
    for name, m in models.items():
        m.fit(A, B)
        scores[name] = average_precision_score(yva, m.predict_proba(scaler.transform(Xva))[:, 1])
    name = max(scores, key=scores.get); model = models[name]
    threshold = best_threshold(yva, model.predict_proba(scaler.transform(Xva))[:, 1])
    normal = scaler.transform(Xtr)[ytr == 0]
    iso = IsolationForest(random_state=1).fit(normal)
    auto = MLPRegressor(hidden_layer_sizes=(12, 4, 12), max_iter=60, random_state=1).fit(normal[:10000], normal[:10000])
    error_limit = float(np.quantile(((auto.predict(normal) - normal) ** 2).mean(1), .99))
    p = model.predict_proba(scaler.transform(Xte))[:, 1]; hit = p >= threshold
    metrics = {"model": name, "threshold": threshold, "recall": float(hit[yte == 1].mean()),
               "false_positive_rate": float(hit[yte == 0].mean()),
               "pr_auc": float(average_precision_score(yte, p)), "roc_auc": float(roc_auc_score(yte, p)),
               "test_rows": int(len(yte)), "test_frauds": int(yte.sum()), "validation_pr_auc": scores,
               "data": "synthetic"}
    bundle = {"model": model, "scaler": scaler, "iso": iso, "auto": auto, "error_limit": error_limit,
              "threshold": threshold, "columns": list(X.columns), "typical": np.median(normal, axis=0),
              "reference": Xtr[NUM].sample(5000, random_state=1), "metrics": metrics}
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); joblib.dump(bundle, path)
    return bundle

def load(path=MODEL):
    return joblib.load(path) if Path(path).exists() else train(path=path)

def explain(bundle, row):
    """XGBoost: exact TreeSHAP. Other models: effect of replacing each value with a typical one."""
    model, cols = bundle["model"], bundle["columns"]
    if type(model).__name__ == "XGBClassifier":
        import xgboost as xgb
        values = model.get_booster().predict(xgb.DMatrix(row), pred_contribs=True)[0][:-1]
        method = "SHAP (log-odds)"
    else:
        variants = np.repeat(row, len(cols), axis=0)
        np.fill_diagonal(variants, bundle["typical"])
        values = model.predict_proba(row)[0, 1] - model.predict_proba(variants)[:, 1]
        method = "sensitivity (not SHAP)"
    top = sorted(zip(cols, values), key=lambda z: -abs(z[1]))[:5]
    return method, [{"feature": f, "impact": round(float(v), 4)} for f, v in top]

def score(bundle, txn, why=True):
    start = time.perf_counter()
    row = bundle["scaler"].transform(features(pd.DataFrame([txn])))
    p = float(bundle["model"].predict_proba(row)[0, 1])
    anomaly = bool(bundle["iso"].predict(row)[0] == -1)
    unusual = bool(((bundle["auto"].predict(row) - row) ** 2).mean() > bundle["error_limit"])
    decision = "BLOCK" if p >= bundle["threshold"] else "REVIEW" if anomaly and unusual else "APPROVE"
    result = {"fraud_probability": round(p, 5), "decision": decision,
              "isolation_forest_anomaly": anomaly, "autoencoder_anomaly": unusual}
    if why: result["explanation_method"], result["reasons"] = explain(bundle, row)
    result["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return result

def psi(expected, actual, bins=10):
    """Population Stability Index; above 0.2 usually means meaningful drift."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))[1:-1]
    share = lambda v: np.clip(np.bincount(np.searchsorted(edges, v), minlength=len(edges) + 1) / len(v), 1e-4, None)
    e, a = share(np.asarray(expected)), share(np.asarray(actual))
    return float(((a - e) * np.log(a / e)).sum())

def drift(bundle, df):
    X = features(df)
    return {c: round(psi(bundle["reference"][c], X[c]), 4) for c in NUM}
