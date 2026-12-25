import os
import random
import numpy as np
from locust import HttpUser, between, task

mode = os.environ.get("MODE", "normal")
rows = np.load(mode + ".npy").tolist()


class Reader(HttpUser):
    wait_time = between(.5, 2)

    @task
    def predict(self):
        row = random.choice(rows)
        data = {"category_id": int(row[0]), "features": row[1:]}
        self.client.post("/v1/predict", json=data, timeout=5)
