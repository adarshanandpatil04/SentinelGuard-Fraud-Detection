"""Stores the trained model in the local S3 stand-in (data is lost when it stops)."""
import boto3
s3 = boto3.client("s3", endpoint_url="http://localhost:5000", region_name="us-east-1",
                  aws_access_key_id="local", aws_secret_access_key="local")
s3.create_bucket(Bucket="sentinel-models")
s3.upload_file("models/model.joblib", "sentinel-models", "model.joblib")
print([o["Key"] for o in s3.list_objects_v2(Bucket="sentinel-models")["Contents"]])
