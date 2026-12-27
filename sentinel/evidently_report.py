"""Evidently drift report (pip install "evidently>=0.7")."""
import sys, pandas as pd
from sentinel.core import load, features, NUM
if __name__ == "__main__":
    from evidently import Report
    from evidently.presets import DataDriftPreset
    ref = load()["reference"]; cur = features(pd.read_csv(sys.argv[1]))[NUM]
    Report([DataDriftPreset()]).run(reference_data=ref, current_data=cur).save_html("drift.html")
