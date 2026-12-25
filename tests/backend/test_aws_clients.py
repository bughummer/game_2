"""The S3 client signs pre-signed URLs with SigV4, so a browser upload's Content-Type matches.

Offline: building a client and pre-signing a URL make no network call.
"""

from urllib.parse import parse_qs, urlparse

from backend.aws.clients import build_client
from backend.config import Settings


def _settings() -> Settings:
    return Settings(aws_region="us-east-1")


def test_s3_presigned_put_is_sigv4_and_leaves_content_type_unsigned(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    client = build_client("s3", _settings())

    url = client.generate_presigned_url(
        "put_object",
        Params={"Bucket": "b", "Key": "k.csv", "ServerSideEncryption": "AES256"},
        ExpiresIn=60,
    )

    query = parse_qs(urlparse(url).query)
    assert query["X-Amz-Algorithm"] == ["AWS4-HMAC-SHA256"]
    signed = query["X-Amz-SignedHeaders"][0].split(";")
    assert "content-type" not in signed
    assert "AWSAccessKeyId" not in query  # the SigV2 form


def test_an_explicit_signature_version_still_wins(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.delenv("AWS_PROFILE", raising=False)

    client = build_client("s3", _settings(), signature_version="s3v4")

    assert client.meta.config.signature_version == "s3v4"
