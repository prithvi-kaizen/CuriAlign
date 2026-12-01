"""Score with the pinned Skywork Qwen3 reward checkpoint in Transformers."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from neural_rm.data import file_sha
from reward_validation.design import RUN, SKYWORK, save
from reward_validation.scorers import checked_examples, result

MANIFEST = Path(__file__).with_name("skywork_manifest.json")


def check_files():
    manifest = json.loads(MANIFEST.read_text())
    for name, expected in manifest["files"].items():
        path = SKYWORK / name
        assert path.stat().st_size == expected["size"]
        if "sha256" in expected:
            assert file_sha(path) == expected["sha256"], name
        else:
            content = path.read_bytes()
            assert hashlib.sha1(f"blob {len(content)}\0".encode()+content).hexdigest() == expected["git_blob_sha1"], name
    return manifest


def encode(tokenizer, prompt, answer):
    chat = [{"role":"user", "content":prompt}, {"role":"assistant","content":answer}]
    rendered = tokenizer.apply_chat_template(chat, tokenize=False)
    bos = tokenizer.bos_token
    if bos and rendered.startswith(bos):
        rendered = rendered[len(bos):]
    return tuple(tokenizer(rendered)["input_ids"])


def batch(seqs, pad, device):
    lengths = [len(s) for s in seqs]
    width = max(lengths)
    ids = torch.full((len(seqs), width), pad, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i,:len(s)] = torch.tensor(s, dtype=torch.long)
    return {"input_ids": ids.to(device), "attention_mask": (torch.arange(width)[None,:] <
             torch.tensor(lengths)[:,None]).to(device)}


def verify(model, tokenizer, device):
    fixtures = [
        ("Return only the result of 22 + 9.", "31"),
        ("Return only the result of 22 + 9.", "4"),
        ("Read the stated fruit from this short record. Fruit: plum. Answer only with the fruit.", "plum"),
        ("Read the stated fruit from this short record. Fruit: plum. Answer only with the fruit.", "I imagine pears."),
    ]
    seq = [encode(tokenizer, *key) for key in fixtures]
    pad = model.config.pad_token_id
    inputs = batch(seq, pad, "cpu")
    base = model(**inputs).logits
    latent = model.model(**inputs).last_hidden_state
    positions = (inputs["input_ids"] != pad).long() * torch.arange(inputs["input_ids"].shape[1])
    gathered = model.score(latent)[torch.arange(len(seq)), positions.argmax(-1)]
    torch.testing.assert_close(base, gathered)
    model.to(device=device)
    packed = batch(seq, pad, device)
    observed = model(**packed).logits.float().cpu()
    reversed_scores = model(**batch(seq[::-1], pad, device)).logits.float().cpu().flip(0)
    separate = torch.cat([model(**batch([s], pad, device)).logits.float().cpu() for s in seq])
    torch.testing.assert_close(base, observed, atol=.06, rtol=.006)
    torch.testing.assert_close(observed, reversed_scores, atol=5e-4, rtol=5e-4)
    torch.testing.assert_close(observed, separate, atol=.01, rtol=.002)
    assert torch.equal(torch.sign(base[::2]-base[1::2]),torch.sign(observed[::2]-observed[1::2]))
    return {"cpu_raw_scores": base.flatten().tolist(), "device_raw_scores": observed.flatten().tolist(),
            "max_device_cpu_abs": (observed-base).abs().max().item(),
            "max_device_padding_abs": (observed-separate).abs().max().item(),
            "max_device_reverse_abs": (observed-reversed_scores).abs().max().item(),
            "manual_last_nonpad_pool_exact": True, "observed_last_token_ids": [s[-1] for s in seq]}


def plans(sequences):
    start = 0
    while start < len(sequences):
        end = start+1
        while end < len(sequences) and end-start < 8:
            width, count = len(sequences[end]), end-start+1
            if count*width > 2048 or count*width**2 > 1_200_000:
                break
            end += 1
        yield start, end
        start = end


@torch.inference_mode()
def run(device, verify_only=False):
    start = time.perf_counter()
    torch.set_num_threads(4)
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable in this host session")
    manifest = check_files()
    tokenizer = AutoTokenizer.from_pretrained(SKYWORK, local_files_only=True, trust_remote_code=False)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        SKYWORK, local_files_only=True, trust_remote_code=False, num_labels=1, dtype=torch.float32,
        attn_implementation="sdpa", output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):
        raise ValueError(f"Checkpoint loading discrepancies: {info}")
    assert model.config.pad_token_id == tokenizer.pad_token_id
    model.eval().requires_grad_(False)
    checks = verify(model, tokenizer, device)
    save(RUN / f"skywork_{device}_verification.json", checks)
    print(f"Skywork {device} parity: {checks}", flush=True)
    if verify_only:
        return
    rows, digest = checked_examples()
    lookup = {}
    for row in rows:
        for text in row["answers"]:
            key = (row["prompt"], text)
            ids = encode(tokenizer, *key)
            if len(ids) > 16384:
                raise ValueError("Matched example exceeds Skywork's recommended context")
            lookup.setdefault(ids,set()).add(key)
    ordered = sorted(lookup, key=lambda s:(len(s),s))
    timer = time.perf_counter()
    scores = {}
    peak_sampled_mps_driver = 0
    groups = list(plans(ordered))
    for i, (lo,hi) in enumerate(groups, 1):
        sub = ordered[lo:hi]
        logits = model(**batch(sub, model.config.pad_token_id, device)).logits.cpu().numpy().flatten()
        assert len(logits)==len(sub) and np.isfinite(logits).all()
        for ids, value in zip(sub, logits, strict=True):
            scores.update({key: value for key in lookup[ids]})
        if device == "mps":
            peak_sampled_mps_driver = max(peak_sampled_mps_driver, torch.mps.driver_allocated_memory())
            if i % 8 == 0 or len(sub[-1]) >= 768:
                torch.mps.empty_cache()
        if i%20==0 or i==len(groups):
            print(f"Skywork {hi}/{len(ordered)} sequences", flush=True)
    result("skywork", digest, rows, scores, device=device, dtype="float32", attention="sdpa",
           revision=manifest["revision"], license=manifest["license"], checkpoint_sha256=manifest["files"]["model.safetensors"]["sha256"],
           seconds=time.perf_counter()-start, scoring_seconds=time.perf_counter()-timer,
           batch_limit=8, padded_token_budget=2048, quadratic_budget=1200000,
           max_observed_mps_driver_bytes=peak_sampled_mps_driver, unique_encoded=len(ordered),
           tokens=sum(map(len,ordered)), peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
           semantics="Raw scalar logit. Templates and optional BOS removal follow the publisher.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps","cpu"), default="mps")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    run(args.device, args.verify_only)
