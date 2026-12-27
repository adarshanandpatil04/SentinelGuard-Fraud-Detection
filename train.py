import json, sys, pandas as pd
from sentinel.core import train
bundle = train(pd.read_csv(sys.argv[1]) if len(sys.argv) > 1 else None)
open("models/metrics.json", "w").write(json.dumps(bundle["metrics"], indent=2))
print(json.dumps(bundle["metrics"], indent=2))
