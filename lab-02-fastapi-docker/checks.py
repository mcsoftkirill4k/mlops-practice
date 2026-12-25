from concurrent.futures import ThreadPoolExecutor
from client_test import payload, API_URL
import requests
import numpy as np
import onnxruntime as ort

model = ort.InferenceSession("ranker.onnx")
x = np.array([[payload["category_id"], *payload["features"]]], np.float32)
expected = model.run(None, {model.get_inputs()[0].name: x})[0].item()


def check(i):
    r = requests.post(API_URL, json=payload, timeout=10)
    assert r.status_code == 200 and abs(r.json()["score"] - expected) < 1e-6
    return r.status_code


with ThreadPoolExecutor(8) as pool:
    print("8 workers, HTTP 200:", list(pool.map(check, range(40))).count(200),
          "direct ONNX:", expected)
for change in [dict(category_id=-1), dict(category_id="15"),
               dict(features=[0]*62), dict(features=[0]*64), dict(extra=1)]:
    r = requests.post(API_URL, json=payload | change, timeout=10)
    print(r.status_code, r.json()["detail"][0]["type"])
    assert r.status_code == 422
