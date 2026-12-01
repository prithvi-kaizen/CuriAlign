"""Measure a contextual rank-4 OLMo2 reward gradient without fitting another RM."""

import json
import time

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np

from grpo.model_setup import chat_ids
from grpo.smoke import load_actor, snapshot_adapters
from neural_rm.data import pair_rows
from neural_rm.encoder import MODEL, memory, write_json
from neural_rm.tokens import padded, terminal_ids
from neural_rm.train import RUN, Head, read_index, subset


def main(output):
    mx.set_cache_limit(256 * 1024**2)
    mx.reset_peak_memory()
    head = Head.load(output / "reward_head.npz")
    train = subset(read_index(output), "rm_train")
    pairs = {row["id"]: row for row in pair_rows() if row["role"] == "rm_train"}
    lengths = [max(row["lengths"]) for row in train]
    target = float(np.quantile(lengths, .9))
    selected = min(train, key=lambda row: (abs(max(row["lengths"]) - target), row["id"]))
    raw = pairs[selected["id"]]

    actor, tokenizer, _ = load_actor(MODEL)
    prefix = chat_ids(tokenizer, raw["prompt"])
    sequences = [terminal_ids(prefix, tokenizer.encode(raw[f"response_{i}"], add_special_tokens=False),
                              tokenizer.eos_token_id) for i in (1, 2)]
    inputs, lengths, _ = padded(sequences, tokenizer.pad_token_id)
    sign = 1.0 if raw["preference_strength"] > 0 else -1.0
    assert lengths.tolist() == selected["lengths"]

    coefficient = mx.array((head.weights / head.scale).astype(np.float32))
    ids = mx.array(inputs)
    indices = mx.array(lengths - 1)
    old = snapshot_adapters(actor)

    def loss(model):
        terminal = model.language_model.model(ids)[mx.arange(2), indices]
        scores = terminal.astype(mx.float32) @ coefficient
        margin = sign * (scores[1] - scores[0])
        return mx.logaddexp(mx.array(0., dtype=mx.float32), -margin)

    start = time.perf_counter()
    value, gradients = nn.value_and_grad(actor, loss)(actor)
    trainables = tree_flatten(gradients)
    total_norm = mx.sqrt(sum(mx.sum(t.astype(mx.float32) ** 2) for _, t in trainables))
    mx.eval(value, total_norm)
    elapsed = time.perf_counter() - start
    measured = memory()
    assert len(trainables) == len(old) == 64
    assert float(total_norm) > 0 and np.isfinite(float(total_norm))
    after = snapshot_adapters(actor)
    for key in old:
        np.testing.assert_array_equal(old[key], after[key])
    result = {**measured, "pair": selected["id"], "lengths": lengths.tolist(),
              "p90_pair_max_length": target, "bt_loss": float(value), "adapter_gradient_l2": float(total_norm),
              "elapsed_forward_and_backward_seconds": elapsed, "trainable_tensors": len(trainables),
              "optimizer_updates": 0, "verified_adapter_arrays_unchanged": True}
    write_json(output / "stronger_rm_preflight.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(RUN)
