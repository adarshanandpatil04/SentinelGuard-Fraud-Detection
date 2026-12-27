"""XGBoost tuning with Optuna. Usage: python -m sentinel.optuna_tune"""
if __name__ == "__main__":
    import json, optuna
    from xgboost import XGBClassifier
    from sklearn.model_selection import cross_val_score
    from sentinel.core import make_data, features
    df = make_data(); X, y = features(df), df.is_fraud
    def objective(t):
        model = XGBClassifier(n_estimators=t.suggest_int("n_estimators", 100, 400), max_depth=t.suggest_int("max_depth", 2, 6),
            learning_rate=t.suggest_float("learning_rate", .01, .2, log=True), scale_pos_weight=t.suggest_float("scale_pos_weight", 1, 100, log=True))
        return cross_val_score(model, X, y, cv=3, scoring="average_precision").mean()
    study = optuna.create_study(direction="maximize"); study.optimize(objective, n_trials=20)
    print(json.dumps(study.best_params, indent=2))
