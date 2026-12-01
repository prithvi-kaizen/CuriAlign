"""Verify the pinned SFT checkpoint and test HF, MLX and quantized inference."""

import argparse
import gc
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

MODEL_ID = "allenai/OLMo-2-0425-1B-SFT"
MODEL_REVISION = "0d85a3d037876ce6ac7d4311d994400fc66ac27f"
WEIGHT_SHA256 = "338aeb8b3049cc9b19ba1f3e6df4b5280f3e002b5ae9e38328a353d8f072d534"
PROBES = (
    "What is 19 plus 23? Reply with just the integer.",
    "Name a primary color.",
    "In one sentence, explain why ice floats.",
)


class QuantizationParityError(ValueError):
    """A quantized checkpoint missed the inference fidelity gate."""


def chat_ids(tokenizer, prompt):
    """Use the same explicit special-token convention in both runtimes."""
    messages = [{"role": "user", "content": prompt}]
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return tuple(tokenizer.encode(rendered, add_special_tokens=False))


def hf_convert(source, safe, evidence):
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    with (source / "pytorch_model.bin").open("rb") as raw:
        checksum = hashlib.file_digest(raw, "sha256").hexdigest()
    if checksum != WEIGHT_SHA256:
        raise ValueError(f"Unexpected Hub weight digest: {checksum}")
    config = json.loads((source / "config.json").read_text())
    if config["model_type"] != "olmo2":
        raise ValueError("Unexpected model architecture")

    safe.mkdir(parents=True)
    for path in source.glob("*.json"):
        shutil.copy2(path, safe / path.name)
    weights = torch.load(
        source / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True
    )
    counts = {str(dtype): sum(x.numel() for x in weights.values() if x.dtype == dtype)
              for dtype in {x.dtype for x in weights.values()}}
    save_file(weights, safe / "model.safetensors", metadata={"format": "pt"})
    del weights
    gc.collect()

    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    model, info = AutoModelForCausalLM.from_pretrained(
        safe, local_files_only=True, trust_remote_code=False, dtype=torch.float32,
        attn_implementation="eager", output_loading_info=True,
    )
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"HF checkpoint load was not exact: {info}")
    model.eval()
    torch.set_num_threads(4)
    probe_ids = [chat_ids(tokenizer, prompt) for prompt in PROBES]
    with torch.inference_mode():
        logits = np.stack([
            model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1].cpu().numpy()
            for ids in probe_ids
        ])
    np.savez(evidence / "hf_logits.npz", logits=logits)
    (evidence / "hf.json").write_text(json.dumps({
        "model": MODEL_ID, "revision": MODEL_REVISION, "source_sha256": checksum,
        "weight_dtypes_and_counts": counts, "prompt_ids": probe_ids,
        "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id,
        "greedy_next_tokens": logits.argmax(axis=-1).tolist(),
    }, indent=2) + "\n")


def kl_from_logits(left, right):
    def logsoftmax(x):
        x = x.astype(np.float64)
        return x - np.logaddexp.reduce(x, axis=-1, keepdims=True)
    log_p, log_q = logsoftmax(left), logsoftmax(right)
    return (np.exp(log_p) * (log_p - log_q)).sum(axis=-1)


def mlx_parity(path, evidence, quantization_bits):
    import mlx.core as mx
    from mlx_lm import load

    quantized = quantization_bits is not None
    if quantized:
        config = json.loads((path / "config.json").read_text())
        if config.get("quantization", {}).get("bits") != quantization_bits:
            raise ValueError("Unexpected MLX checkpoint quantization")
    hf = json.loads((evidence / "hf.json").read_text())
    reference = np.load(evidence / "hf_logits.npz")["logits"]
    model, tokenizer = load(
        str(path), tokenizer_config={"trust_remote_code": False}, trust_remote_code=False
    )
    model.eval()
    # Match the actor precision even for quantized weights. Packed integers stay packed.
    model.set_dtype(mx.float32)
    probe_ids = [list(chat_ids(tokenizer, prompt)) for prompt in PROBES]
    if probe_ids != hf["prompt_ids"]:
        raise AssertionError("Template or token IDs differ from Hugging Face")
    for name in ("eos_token_id", "pad_token_id"):
        if getattr(tokenizer, name) != hf[name]:
            raise AssertionError(f"Different tokenizer {name}")
    logits = np.stack([
        np.asarray(model(mx.array([ids]))[0, -1].astype(mx.float32))
        for ids in probe_ids
    ])
    error = np.abs(reference - logits)
    kl = kl_from_logits(reference, logits)
    result = {
        "model_path": str(path), "quantized": quantized, "quantization_bits": quantization_bits,
        "compute_dtype": "float32", "prompt_count": len(probe_ids), "tokenizer_ids_exact": True,
        "maximum_absolute_logit_error": float(error.max()),
        "mean_absolute_logit_error": float(error.mean()),
        "kl_hf_to_mlx": kl.tolist(), "greedy_next_tokens": logits.argmax(axis=-1).tolist(),
        "hf_greedy_next_tokens": hf["greedy_next_tokens"],
    }
    name = f"mlx_q{quantization_bits}.json" if quantized else "mlx_fp32.json"
    (evidence / name).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    if not np.isfinite(logits).all():
        raise AssertionError("Model inference produced nonfinite logits")
    if not quantized and (
        result["maximum_absolute_logit_error"] > 0.02
        or result["greedy_next_tokens"] != hf["greedy_next_tokens"]
    ):
        raise AssertionError("Unquantized MLX did not reproduce the HF logits and greedy tokens")
    if quantized and float(kl.max()) > 0.25:
        raise QuantizationParityError("Quantized model exceeded the predefined KL bound")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    hf = sub.add_parser("hf")
    hf.add_argument("source", type=Path)
    hf.add_argument("model", type=Path)
    hf.add_argument("evidence", type=Path)
    mlx = sub.add_parser("mlx")
    mlx.add_argument("model", type=Path)
    mlx.add_argument("evidence", type=Path)
    mlx.add_argument("--quantization-bits", type=int, choices=(4, 8))
    args = parser.parse_args()
    args.evidence.mkdir(parents=True, exist_ok=True)
    if args.stage == "hf":
        hf_convert(args.source, args.model, args.evidence)
    else:
        try:
            mlx_parity(args.model, args.evidence, args.quantization_bits)
        except QuantizationParityError as error:
            parser.exit(3, f"{error}\n")


if __name__ == "__main__":
    main()
