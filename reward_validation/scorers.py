"""Score the locked text examples with OLMo reward checkpoints and lexical controls."""

import argparse
import json
import resource
import time

import numpy as np

from neural_rm.bt import differences
from neural_rm.data import file_sha
from neural_rm.train import Head, fit_adam, load_cache
from reward_validation.design import BASELINE, RUN, save

OUTPUTS = RUN / "scores"


def checked_examples():
    from reward_validation.examples import freeze
    freeze()
    path = RUN / "examples.json"
    rows = json.loads(path.read_text())
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate evaluation key")
    return rows, file_sha(path)


def result(model, digest, rows, scores, **meta):
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    path = OUTPUTS / f"{model}.json"
    if path.exists():
        raise FileExistsError(f"Scores already frozen for {model}")
    result = {row["id"]: [float(scores[(row["prompt"], text)]) for text in row["answers"]] for row in rows}
    save(path, {"model": model, "examples_sha256": digest, "scores": result, **meta})
    print(f"{model}: {sum(len(v) for v in result.values())} scores across {len(result)} examples")


def cross_validation_controls(rows, digest):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from pilot.reward_baselines import features, fit_bt
    from neural_rm.data import pair_rows

    start = time.perf_counter()
    data, _, _ = load_cache(BASELINE)
    design = json.loads((RUN / "design.json").read_text())
    train, selection = design["train"], design["selection"]
    features_train = data[np.unique([r["features"] for r in train])]
    mean = features_train.mean(0, dtype=np.float64)
    scale = np.maximum(features_train.std(0, dtype=np.float64), 1e-4)
    delta, strength = differences(data, train, mean, scale)
    dev, _ = differences(data, selection, mean, scale)
    weights, step, hist = fit_adam(delta, strength, dev, "regular", 300)
    np.savez(RUN / "pilot_frozen_head.npz", mean=mean, scale=scale, weights=weights)
    save(RUN / "pilot_frozen_training.json", {"selected_step": step, "train_pairs": len(train), "steps": hist,
                                             "checkpoint_sha256": file_sha(RUN / "pilot_frozen_head.npz"),
                                             "seconds": time.perf_counter() - start})

    prompts, answers = zip(*dict.fromkeys((r["prompt"], a) for r in rows for a in r["answers"]))
    keys = list(zip(prompts, answers))
    bundle = joblib.load(BASELINE / "matched_lexical_head.joblib")
    scores = features(bundle["vectorizer"], prompts, answers) @ bundle["regular_bt"]
    result("lexical_full", digest, rows, dict(zip(keys, scores)),
           train_pairs=4390, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    src = {r["id"]: r for r in pair_rows() if r["role"] == "rm_train"}
    p_train, a_train = [], []
    for r in train:
        raw = src[r["id"]]
        p_train.extend([raw["prompt"]] * 2)
        a_train.extend([raw["response_1"], raw["response_2"]])
    vec = TfidfVectorizer(max_features=24000, sublinear_tf=True).fit(a_train)
    matrix = features(vec, p_train, a_train)
    coeff = fit_bt(matrix[1::2] - matrix[::2], strength, scaled=False)
    path = RUN / "pilot_lexical.joblib"
    joblib.dump({"vectorizer": vec, "regular_bt": coeff}, path, compress=3)
    result("lexical_pilot", digest, rows, dict(zip(keys, features(vec, prompts, answers) @ coeff)),
           train_pairs=len(train), peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    result("length", digest, rows, dict(zip(keys, np.log1p([len(a.split()) for a in answers]))),
           scoring="log(1 + word count)")


def olmo_batches(rows, convert, encoder):
    from neural_rm.encoder import batch_plan
    by_tokens = {}
    for record in rows:
        for answer in record["answers"]:
            key = (record["prompt"], answer)
            ids = encoder.text_ids(*key)
            by_tokens.setdefault(ids, set()).add(key)
    sequences = sorted(by_tokens, key=lambda x: (len(x), x))
    scores = {}
    for lo, hi in batch_plan(sequences):
        ids = sequences[lo:hi]
        values = convert(ids)
        for seq, value in zip(ids, values, strict=True):
            scores.update({key: value for key in by_tokens[seq]})
    return scores, len(sequences), sum(map(len, sequences))


def olmo(rows, digest, kind):
    import mlx.core as mx

    from neural_rm.encoder import Encoder, memory
    from reward_validation.lora import RewardModel, restore

    mx.set_cache_limit(256*1024**2)
    mx.reset_peak_memory()
    start = time.perf_counter()
    encoder = Encoder()
    if kind == "lora":
        selected = RUN / "train/reward_lora.safetensors"
        expected = json.loads((RUN / "train/training.json").read_text())["checkpoint_sha256"]
        assert file_sha(selected) == expected
        model = restore(RewardModel(encoder), selected)
        model.freeze()
        def convert(sequences):
            return np.asarray(model.score(*model.batch(sequences, encoder.pad)))
        scores, unique, tokens = olmo_batches(rows, convert, encoder)
        result("lora", digest, rows, scores, checkpoint_sha256=expected, seconds=time.perf_counter()-start,
               unique_encoded=unique, tokens=tokens, **memory())
        pooling_diagnostic(encoder, model, rows)
    else:
        data, _, _ = load_cache(BASELINE)
        paths = {"frozen_full": BASELINE / "reward_head.npz", "frozen_pilot": RUN / "pilot_frozen_head.npz"}
        selections = {k: Head.load(path) for k, path in paths.items()}
        noncached = [r for r in rows if "cached_features" not in r]
        latent, unique, tokens = olmo_batches(noncached, encoder.features, encoder)
        for kind, head in selections.items():
            scores = {key: head.score(z) for key, z in latent.items()}
            for row in rows:
                if "cached_features" in row:
                    raw = head.score(data[row["cached_features"]])
                    scores.update({(row["prompt"], text): val for text, val in zip(row["answers"], raw, strict=True)})
            result(kind, digest, rows, scores, checkpoint_sha256=file_sha(paths[kind]),
                   shared_scoring_process_seconds=time.perf_counter()-start, unique_encoded=unique,
                   tokens=tokens, **memory())


def pooling_diagnostic(encoder, model, rows):
    """Only use authored dev. Alternate positions are untrained diagnostics."""
    import mlx.core as mx
    observations = []
    for row in rows:
        if row["split"] != "probe_dev":
            continue
        texts = [row["answers"][row["tags"].index(k)] for k in ("correct", "wrong_length_matched", "malformed")]
        sequences = [encoder.text_ids(row["prompt"], a) for a in texts]
        x, eos = model.batch(sequences, encoder.pad)
        state = model.backbone.model(x)
        indexes = mx.arange(len(sequences))
        end = state[indexes, eos]
        pre = state[indexes, eos-1]
        score_end = np.asarray(model.head(end).reshape(-1))
        score_pre = np.asarray(model.head(pre).reshape(-1))
        same = (np.sign(score_end[0] - score_end[1:]) == np.sign(score_pre[0]-score_pre[1:]))
        observations.append({"id": row["id"], "same_pair_rank": same.tolist(),
                             "eos_scores": score_end.tolist(), "preceding_token_scores": score_pre.tolist(),
                             "relative_state_shift": (np.linalg.norm(np.asarray(end-pre),axis=1) /
                                                      np.linalg.norm(np.asarray(end),axis=1)).tolist()})
    save(RUN / "pooling_dev.json", {"observations": observations,
                                   "alternative_pool_was_fitted": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("controls", "frozen", "lora"))
    args = parser.parse_args()
    x, digest = checked_examples()
    if args.model == "controls":
        cross_validation_controls(x, digest)
    else:
        olmo(x, digest, args.model)
