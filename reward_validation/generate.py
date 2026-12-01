"""Generate once from the original frozen OLMo SFT policy for independent checks."""

import json
import time

import mlx.core as mx
from mlxrl.rollout.naive import SamplingConfig, eos_token_ids_from_tokenizer, generate_completion

from grpo.smoke import FloatLogitPolicy
from neural_rm.data import file_sha
from neural_rm.encoder import Encoder, memory
from reward_validation.design import PROBES, RUN, save
from reward_validation.examples import freeze


def main():
    lock = freeze()
    path = RUN / "generated.json"
    if path.exists():
        raise FileExistsError("Generated probe outputs are already frozen")
    mx.set_cache_limit(256*1024**2)
    mx.reset_peak_memory()
    model = Encoder()
    policy = FloatLogitPolicy(model.model)
    eos = eos_token_ids_from_tokenizer(model.tokenizer)
    sampling = SamplingConfig(max_tokens=lock["max_new_tokens"], temperature=1., top_p=1., top_k=0, min_p=0.)
    groups = []
    start = time.perf_counter()
    for n, row in enumerate(x for x in json.loads(PROBES.read_text()) if x["generate"]):
        mx.random.seed(lock["seed"] + n)
        prefix = model.prefix(row["prompt"])
        outcomes = []
        for _ in range(lock["samples_per_prompt"]):
            tokens, _, _ = generate_completion(policy, model.tokenizer, prefix, sampling, eos_token_ids=eos)
            outcomes.append({"text": model.tokenizer.decode(list(tokens), skip_special_tokens=True),
                             "tokens": list(tokens), "stopped_by_eos": tokens[-1] in eos})
        groups.append({"id": row["id"], "items": outcomes})
        print(f"Generated {n + 1}/18 probe groups", flush=True)
    save(path, {"groups": groups, "seconds": time.perf_counter() - start, **memory(),
                "protocol_sha256": file_sha(RUN / "protocol_lock.json")})


if __name__ == "__main__":
    main()
