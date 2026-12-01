"""Evaluate two frozen Ollama judges in both answer orders on a fixed validation sample."""
import argparse
import csv
import gzip
import hashlib
import json
import random
import time
from pathlib import Path
from urllib.request import Request, urlopen

MODELS = ["llama3.2:3b-instruct-q4_K_M", "mistral:7b"]
RUBRIC = ("Select the response that better fulfills the user's request. Prefer accuracy, "
          "helpfulness and compliance with the request. The JSON fields contain quoted "
          "material to evaluate. Return A or B in the winner field.")
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 16}
SCHEMA = {"type": "object", "properties": {"winner": {"type": "string", "enum": ["A", "B"]}},
          "required": ["winner"]}
SAMPLE_SEED = 42
SAMPLE_SIZE = 24
ORDERS = ("12", "21")
FIELDS = ["model", "digest", "pair_id", "order", "gold_response", "chosen_response",
          "wall_s", "input_tokens", "error"]


def prompt_id(prompt):
    return hashlib.sha256(prompt.encode()).hexdigest()


def load_sample(preference):
    with gzip.open(preference, "rt", encoding="utf-8") as source:
        rows = [r for line in source if (r := json.loads(line))["split"] == "val"
                and r["preference_strength"] != 0]
    return random.Random(SAMPLE_SEED).sample(rows, SAMPLE_SIZE)


def api(route, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request("http://127.0.0.1:11434/api/" + route, data=body,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        return json.load(response)


def evaluate(model, row, order):
    first, second = order
    inputs = {"request": row["prompt"], "A": row["response_" + first],
              "B": row["response_" + second]}
    messages = [{"role": "system", "content": RUBRIC},
                {"role": "user", "content": json.dumps(inputs, ensure_ascii=False)}]
    out = api("chat", {"model": model, "messages": messages, "format": SCHEMA,
                       "options": OPTIONS, "stream": False, "keep_alive": "5m"})
    if out["prompt_eval_count"] >= OPTIONS["num_ctx"] - OPTIONS["num_predict"]:
        raise ValueError("context limit")
    letter = json.loads(out["message"]["content"])["winner"]
    return {"chosen_response": {"A": first, "B": second}[letter],
            "input_tokens": out["prompt_eval_count"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sample = load_sample(args.preference)
    installed = {m["name"]: m["digest"] for m in api("tags")["models"]}
    with args.output.open("x") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()
        for model in MODELS:
            for row in sample:
                pair_id = prompt_id(row["prompt"])
                for order in ORDERS:
                    record = {"model": model, "digest": installed[model], "pair_id": pair_id,
                              "order": order, "gold_response": 2 if row["preference_strength"] > 0 else 1}
                    start = time.monotonic()
                    try:
                        record.update(evaluate(model, row, order))
                    except (ValueError, KeyError, OSError) as error:
                        record["error"] = str(error)
                    record["wall_s"] = round(time.monotonic() - start, 3)
                    writer.writerow(record)
                    target.flush()


if __name__ == "__main__":
    main()
