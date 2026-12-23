"""Compare warm HTTP request costs on fixed inputs. Run once per checkout/environment."""

import argparse
import json
import statistics
import time

import torch
from fastapi.testclient import TestClient

# Both releases expose this namespace. Select the checkout with PYTHONPATH.
from quickverdict import __version__
from quickverdict.engine import Engine
from quickverdict.server import create_app

QUESTION = {"type": "noul", "instructions": "Does the customer ask for a refund?"}
CASES = {
    "one": {"refund": QUESTION},
    "mixed": {
        "refund": QUESTION,
        "topic": {"type": "choice", "criteria": {"billing": None, "delivery": None, "other": None}},
        "urgency": {"type": "score", "criteria": ["routine", "urgent", "blocked"]},
    },
    "duplicate": {f"refund_{i}": QUESTION for i in range(8)},
}


def measure(client, questions, repeats):
    payload = {"model": "jupiter", "questions": questions, "state": "I paid twice. Please refund the second charge."}
    timings = []
    for i in range(repeats + 2):
        start = time.perf_counter()
        response = client.post("/v1/systemone", json=payload)
        elapsed = time.perf_counter() - start
        response.raise_for_status()
        if i >= 2:
            timings.append(1000 * elapsed)
    return {"median_ms": round(statistics.median(timings), 3),
            "input_tokens": response.json()["usage"]["input_tokens"],
            "cache": response.headers.get("x-jupiter-cache", "off")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--cache", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    engine = Engine(args.model, device=args.device)
    app = create_app(engine, cache_ttl=300) if args.cache else create_app(engine)
    print(json.dumps({"version": __version__, "model": args.model, "device": engine.device,
                      "source": Engine.__module__, "repeats": args.repeats}))
    with TestClient(app) as client:
        for name, questions in CASES.items():
            print(name, json.dumps(measure(client, questions, args.repeats)), flush=True)


if __name__ == "__main__":
    main()
