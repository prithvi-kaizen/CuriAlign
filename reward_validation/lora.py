"""Supervised regular BT on pair microbatches with frozen INT8 OLMo2."""

import argparse
import gc
import hashlib
import json
import math
import random
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlxrl.policy.model import LoRAConfig, inject_lora_adapters
import numpy as np

from neural_rm.data import file_sha, pair_rows
from neural_rm.encoder import CONTEXT, FEATURE_DIM, Encoder, memory
from neural_rm.tokens import padded
from reward_validation.design import CUTS, RUN, SEED, bucket, save

ACCUMULATION = 4
HEAD_LR, LORA_LR = 3e-4, 2e-5
CLIP = 5.0
LORA = LoRAConfig(rank=4, scale=8., dropout=0., target_suffixes=("q_proj", "v_proj"))


def trainable(name):
    return name == "head.weight" or name.endswith((".lora_a", ".lora_b"))


class RewardModel(nn.Module):
    def __init__(self, encoder, checkpointing=False):
        super().__init__()
        self.backbone = encoder.model
        targets = inject_lora_adapters(self.backbone, LoRAConfig(
            rank=LORA.rank, scale=LORA.scale, dropout=LORA.dropout,
            target_suffixes=LORA.target_suffixes, grad_checkpoint=checkpointing))
        assert set(targets) == {"self_attn.q_proj", "self_attn.v_proj"}, targets
        self.backbone.freeze()
        self.backbone.unfreeze(keys=["lora_a", "lora_b"])
        self.backbone.set_dtype(mx.float32)
        self.head = nn.Linear(FEATURE_DIM, 1, bias=False)
        # A nonzero initial projection allows gradients to reach the fresh LoRA B matrices.
        self.head.weight = mx.random.normal((1, FEATURE_DIM), dtype=mx.float32) * .002
        leaves = tree_flatten(self.trainable_parameters())
        assert len(leaves) == 65 and all(trainable(k) for k, _ in leaves)
        assert all(np.count_nonzero(np.asarray(v)) == 0 for k, v in leaves if k.endswith(".lora_b"))
        self.eval()

    def score(self, inputs, last):
        state = self.backbone.model(inputs)[mx.arange(inputs.shape[0]), last]
        return self.head(state.astype(mx.float32)).reshape(-1)

    def batch(self, sequences, pad):
        tokens, lengths, _ = padded(sequences, pad)
        if tokens.shape[1] > CONTEXT:
            raise ValueError("Whole response exceeds context")
        return mx.array(tokens), mx.array(lengths - 1)


def bt_loss(scores, direction):
    return mx.logaddexp(mx.array(0., dtype=mx.float32), -direction * (scores[1] - scores[0]))


def snapshot(model):
    return {k: np.array(v) for k, v in tree_flatten(model.trainable_parameters())}


def base_digest(model):
    digest = hashlib.sha256()
    for key, value in sorted(tree_flatten(model.parameters())):
        if not trainable(key):
            arr = np.asarray(value)
            digest.update(f"{key}:{arr.dtype}:{arr.shape}\n".encode())
            digest.update(memoryview(np.ascontiguousarray(arr)).cast("B"))
    return digest.hexdigest()


def encode_pairs(encoder, selections, source):
    result = {}
    for row in selections:
        raw = source[row["id"]]
        assert raw["role"] == row["role"] and raw["preference_strength"] == row["strength"]
        sequences = tuple(encoder.text_ids(raw["prompt"], raw[f"response_{i}"]) for i in (1, 2))
        assert tuple(map(len, sequences)) == tuple(row["lengths"])
        result[row["id"]] = (sequences, 1 if row["strength"] > 0 else -1)
    return result


def norms(g):
    flat = tree_flatten(g)
    categories = {"head": "head.weight", "a": ".lora_a", "b": ".lora_b"}
    values = {key: mx.sqrt(sum(mx.sum(v**2) for k, v in flat if k.endswith(suffix)))
              for key, suffix in categories.items()}
    mx.eval(values)
    return {k: float(v) for k, v in values.items()}


def validate(model, encoder, rows, pairs):
    model.eval()
    margins = []
    for row in rows:
        ids, sign = pairs[row["id"]]
        scores = np.asarray(model.score(*model.batch(ids, encoder.pad)))
        margins.append(float(sign * (scores[1] - scores[0])))
    model.train()
    margins = np.array(margins)
    return {"loss": float(np.logaddexp(0, -margins).mean()),
            "accuracy": float(((1 + np.sign(margins))/2).mean()), "pairs": len(rows)}


def change_stats(initial, final):
    return {key: {"changed_tensors": sum(not np.array_equal(initial[k], final[k]) for k in initial if k.endswith(suffix)),
                  "max_abs": max(float(np.max(np.abs(initial[k] - final[k]))) for k in initial if k.endswith(suffix))}
            for key, suffix in (("head", "head.weight"), ("lora_a", ".lora_a"), ("lora_b", ".lora_b"))}


def checkpoint(model, path):
    mx.save_safetensors(str(path), dict(tree_flatten(model.trainable_parameters())))


def restore(model, path):
    saved = mx.load(str(path))
    expected = dict(tree_flatten(model.trainable_parameters()))
    if set(expected) != set(saved) or any(saved[k].shape != v.shape for k, v in expected.items()):
        raise ValueError("Reward checkpoint has unexpected tensors")
    model.update(tree_unflatten(list(saved.items())))
    mx.eval(model.parameters())
    return model


def schedule(train):
    rng = random.Random(SEED)
    groups = []
    for b in range(len(CUTS)):
        rows = sorted((p for p in train if bucket(p) == b), key=lambda p: (max(p["lengths"]), p["id"]))
        assert len(rows) % ACCUMULATION == 0
        groups.extend((b, rows[i:i+ACCUMULATION]) for i in range(0, len(rows), ACCUMULATION))
    rng.shuffle(groups)
    return groups


def main(dry_run=False):
    work = RUN / ("preflight" if dry_run else "train")
    work.mkdir(parents=True, exist_ok=False)
    data = json.loads((RUN / "design.json").read_text())
    all_train, dev = data["train"], data["selection"]
    assert {r["role"] for r in all_train} == {"rm_train"} and {r["role"] for r in dev} == {"rm_dev"}
    groups = schedule(all_train)
    if dry_run:
        groups = [next(g for g in groups if g[0] == b) for b in range(len(CUTS))]
        dev = dev[:4]
    mx.random.seed(SEED)
    mx.set_cache_limit(256 * 1024**2)
    mx.reset_peak_memory()
    start = time.perf_counter()
    encoder = Encoder()
    model = RewardModel(encoder, checkpointing=True)
    source = {p["id"]: p for p in pair_rows() if p["role"] in ("rm_train", "rm_dev")}
    pairs = encode_pairs(encoder, all_train + dev, source)
    initial = snapshot(model)
    base_before = base_digest(model)
    opt = optim.MultiOptimizer([optim.Adam(HEAD_LR), optim.Adam(LORA_LR)],
                               [lambda path, _: path == "head.weight"])
    opt.init(model.trainable_parameters())
    dev_log = [{"step": 0, **validate(model, encoder, dev, pairs)}]
    records = []
    best = None
    grad = nn.value_and_grad(model, lambda m, x, last, sign: bt_loss(m.score(x, last), sign))
    for step, (b, rows) in enumerate(groups, 1):
        mx.reset_peak_memory()
        before = time.perf_counter()
        accum, losses, token_count, padded_count = None, [], 0, 0
        for row in rows:
            ids, sign = pairs[row["id"]]
            x, last = model.batch(ids, encoder.pad)
            loss, g = grad(model, x, last, sign)
            accum = g if accum is None else tree_map(lambda a, y: a + y, accum, g)
            mx.eval(loss, accum)
            losses.append(float(loss))
            token_count += sum(map(len, ids))
            padded_count += math.prod(x.shape)
            del g, loss, x, last
        elapsed = time.perf_counter() - before
        opt_start = time.perf_counter()
        average = tree_map(lambda a: a / len(rows), accum)
        n = norms(average)
        total = math.sqrt(sum(v*v for v in n.values()))
        if not math.isfinite(total) or not np.isfinite(losses).all():
            raise FloatingPointError("Nonfinite loss or gradient")
        if step == 1 and not (n["head"] > 0 and n["b"] > 0 and n["a"] == 0):
            raise AssertionError(f"Fresh reward gradient pattern differs: {n}")
        if step == 2 and not (n["head"] > 0 and n["b"] > 0 and n["a"] > 0):
            raise AssertionError(f"Updated reward gradient pattern differs: {n}")
        scale = min(1., CLIP / max(total, 1e-12))
        opt.update(model, tree_map(lambda a: a * scale, average))
        mx.eval(model.trainable_parameters(), opt.state)
        opt_s = time.perf_counter() - opt_start
        rec = {"step": step, "bucket": b, "pair_ids": [r["id"] for r in rows],
               "loss": float(np.mean(losses)), "min_pair_loss": min(losses), "max_pair_loss": max(losses),
               "gradient_l2": n, "clip_scale": scale, "actual_tokens": token_count,
               "padded_tokens": padded_count, "forward_backward_s": elapsed, "optimizer_s": opt_s,
               **memory()}
        records.append(rec)
        with (work / "steps.jsonl").open("a") as log:
            print(json.dumps(rec), file=log)
        print(f"Step {step}/{len(groups)} bucket {b}, BT {rec['loss']:.3f}, "
              f"{elapsed+opt_s:.2f}s, {rec['mlx_peak_bytes']/1e9:.2f} GB", flush=True)
        del accum, average
        if step == len(groups)//2 or step == len(groups):
            result = {"step": step, **validate(model, encoder, dev, pairs)}
            dev_log.append(result)
            checkpoint(model, work / f"step_{step}.safetensors")
            if best is None or result["loss"] < best["loss"]:
                best = result
                checkpoint(model, work / "reward_lora.safetensors")
            print(f"Development at step {step}: {result}", flush=True)
    final = snapshot(model)
    assert base_before == base_digest(model)
    changes = change_stats(initial, final)
    assert all(v["changed_tensors"] > 0 for v in changes.values())
    path = work / "reward_lora.safetensors"
    restore(model, path)
    assert base_before == base_digest(model)
    selected = snapshot(model)
    assert all(v["changed_tensors"] > 0 for v in change_stats(initial, selected).values())
    replay = validate(model, encoder, dev, pairs)
    assert all(replay[k] == best[k] for k in ("loss", "accuracy"))
    report = {"seed": SEED, "pairs": len(groups)*ACCUMULATION, "optimizer_updates": len(groups),
              "selected": best, "development": dev_log, "checkpoint_sha256": file_sha(path),
              "selected_weight_changes": change_stats(initial, selected), "base_sha_before_after": base_before,
              "base_frozen_bit_identical": True, "fresh_lora_only": True, "parameter_count": sum(v.size for v in selected.values()),
              "reload_same_dev_metrics": True, "lr_head": HEAD_LR, "lr_lora": LORA_LR,
              "pairs_per_optimizer_update": ACCUMULATION, "pair_microbatch": 1,
              "activation_checkpointing": True, "clip_norm": CLIP, "wall_s": time.perf_counter() - start,
              "design_sha256": file_sha(RUN / "design.json")}
    save(work / "training.json", report)
    print(json.dumps(report, indent=2), flush=True)
    gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    main(parser.parse_args().preflight)
