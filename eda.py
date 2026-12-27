"""Exploratory charts saved to docs/eda.png."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sentinel.core import make_data

df = make_data()
fig, ax = plt.subplots(2, 2, figsize=(11, 8))
df.is_fraud.value_counts().plot.bar(ax=ax[0, 0], title="Class imbalance", logy=True)
for label, g in df.groupby("is_fraud"):
    ax[0, 1].hist(g.amount.clip(upper=10000), bins=40, density=True, alpha=.5, label=f"fraud={label}")
ax[0, 1].set_title("Amount"); ax[0, 1].legend()
df.groupby("merchant_category").is_fraud.mean().plot.bar(ax=ax[1, 0], title="Fraud rate by merchant")
df.groupby(df.timestamp.dt.hour).is_fraud.mean().plot(ax=ax[1, 1], title="Fraud rate by hour")
Path("docs").mkdir(exist_ok=True); fig.tight_layout(); fig.savefig("docs/eda.png", dpi=110)
print("saved docs/eda.png")
