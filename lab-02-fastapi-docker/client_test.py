import os
import json
from pathlib import Path
from time import perf_counter

import requests

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/v1/predict")
payload = json.loads(Path("example.json").read_text())


def send_request():
    start = perf_counter()
    r = requests.post(API_URL, json=payload, timeout=10)
    ms = (perf_counter() - start) * 1000
    print(f"{r.status_code} {ms:.2f} ms {r.text}")
    r.raise_for_status()
    assert r.json()["model_status"] == "ready"
    return r.json()["score"]


if __name__ == "__main__":
    scores = [send_request() for _ in range(5)]
    assert len(set(scores)) == 1
