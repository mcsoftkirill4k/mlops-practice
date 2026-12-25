import os
import time
from openai import OpenAI

base = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
client = OpenAI(base_url=base + "/v1", api_key="ollama")


def measure(prompt):
    start = time.perf_counter()
    first = usage = None
    stream = client.chat.completions.create(
        model="mlops-bot", stream=True, temperature=0,
        messages=[{"role": "user", "content": prompt}],
        stream_options={"include_usage": True}, max_tokens=128)
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            if first is None:
                first = time.perf_counter()
        if chunk.usage:
            usage = chunk.usage
    end = time.perf_counter()
    assert usage and first
    count = usage.completion_tokens
    speed = (count - 1) / (end - first)
    print(f"{usage.prompt_tokens:6} {count:6} {first-start:8.3f}"
          f" {speed:9.2f} {end-start:8.3f}", flush=True)


if __name__ == "__main__":
    prefix = "A pod runs a container in a cluster. "
    print(" input output  TTFT(s)  tokens/s total(s)")
    measure("Объясни роль узла кластера.")
    for run in range(3):
        print(f"Series {run+1}", flush=True)
        for i, n in enumerate((0, 21, 221)):
            marker = str(10 + 3*run + i) + ". "
            measure(marker + prefix*n + "Объясни работу Kubernetes.")
