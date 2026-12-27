import json
from sentinel.core import load, score
bundle = load("models/model.joblib")

def handler(event, context):
    try:
        txn = json.loads(event["body"]) if "body" in event else event
        return {"statusCode": 200, "body": json.dumps(score(bundle, txn, why=False))}
    except (KeyError, ValueError, TypeError) as e:
        return {"statusCode": 400, "body": json.dumps({"error": str(e)})}
