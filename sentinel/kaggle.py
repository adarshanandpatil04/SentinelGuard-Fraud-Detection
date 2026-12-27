"""Train and report on the Kaggle creditcard.csv (Time, V1-V28, Amount, Class). Usage: python -m sentinel.kaggle creditcard.csv"""
import sys, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sentinel.core import best_threshold

def evaluate(df):
    X, y = df.drop(columns="Class"), df["Class"].to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=1)
    Xtr, Xva, ytr, yva = train_test_split(Xtr, ytr, test_size=.25, stratify=ytr, random_state=1)
    s = StandardScaler().fit(Xtr)
    m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(s.transform(Xtr), ytr)
    t = best_threshold(yva, m.predict_proba(s.transform(Xva))[:, 1])
    p = m.predict_proba(s.transform(Xte))[:, 1]
    return {"recall": float((p[yte == 1] >= t).mean()), "false_positive_rate": float((p[yte == 0] >= t).mean()),
            "pr_auc": float(average_precision_score(yte, p))}

if __name__ == "__main__":
    print(evaluate(pd.read_csv(sys.argv[1])))
