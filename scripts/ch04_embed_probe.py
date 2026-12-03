#!/usr/bin/env python3
"""Which Bedrock embedding models can these credentials invoke? Tries each candidate once with a tiny input.
Usage: .venv/bin/python scripts/ch04_embed_probe.py
Prints only model IDs and OK / error codes, never credentials.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from desk.rag.embeddings import extract_vector  # noqa: E402

CANDIDATES = [
    "amazon.titan-embed-text-v2:0",
    "amazon.titan-embed-text-v1",
    "cohere.embed-english-v3",
    "cohere.embed-multilingual-v3",
    "cohere.embed-v4:0",
    "us.cohere.embed-v4:0",
    "global.cohere.embed-v4:0",
]


def body_for(model_id: str) -> dict:
    if "cohere." in model_id:
        return {"texts": ["2 inch brass ball valve"], "input_type": "search_query", "embedding_types": ["float"]}
    if model_id.endswith("v1"):
        return {"inputText": "2 inch brass ball valve"}
    return {"inputText": "2 inch brass ball valve", "dimensions": 1024, "normalize": True}


def main() -> int:
    client = boto3.client("bedrock-runtime", region_name="us-east-1")
    usable = []
    for model_id in CANDIDATES:
        try:
            resp = client.invoke_model(modelId=model_id, body=json.dumps(body_for(model_id)))
            vector = extract_vector(json.loads(resp["body"].read()))
            print(f"OK      {model_id:<34} dims={len(vector)}")
            usable.append(model_id)
        except ClientError as e:
            print(f"FAILED  {model_id:<34} {e.response['Error']['Code']}")
        except Exception as e:  # noqa: BLE001 - report anything else plainly
            print(f"FAILED  {model_id:<34} {type(e).__name__}: {str(e)[:80]}")
    print("\nusable:", ", ".join(usable) or "none")
    if usable:
        print(f"next: echo 'DESK_EMBED_MODEL={usable[0]}' >> .env && desk ingest")
    return 0


if __name__ == "__main__":
    sys.exit(main())
