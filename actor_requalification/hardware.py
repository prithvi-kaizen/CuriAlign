"""Inspect NF4 forward-only feasibility using the existing Olmo 3 source weights."""

import argparse
import importlib.metadata
from pathlib import Path
import resource
import time

from actor_qualification import interface as prior
from actor_qualification.run import pin
from actor_requalification import interface
from actor_requalification.tasks import catalog
from live_repository.benchmark import save


def main():
    import bitsandbytes as bnb
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    weights = pin('olmo3', args.model)
    free, total = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4',
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
    )
    start = time.perf_counter()
    actor = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={'':'cuda:0'},
        quantization_config=config, local_files_only=True,
    ).eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter()-start
    linear_count = sum(isinstance(module, bnb.nn.Linear4bit) for module in actor.modules())
    if not linear_count or not getattr(actor, 'is_loaded_in_4bit', False):
        raise RuntimeError('No verified 4-bit model')
    task = catalog('development')[0]
    _, ids = prior.encode(tokenizer, 'olmo3', interface.messages(task, 'revised', [], False))
    padding = tokenizer.encode(' status', add_special_tokens=False)[-1]
    measurements = []
    with torch.inference_mode():
        for label, probe in [('fixture',ids),('synthetic_max_context',[padding]*(2048-len(ids))+ids)]:
            prompt = torch.tensor([probe], device='cuda')
            torch.cuda.synchronize()
            start = time.perf_counter()
            generated = actor.generate(
                prompt, attention_mask=torch.ones_like(prompt), do_sample=False,
                temperature=None, top_p=None, top_k=None, max_new_tokens=16,
                return_dict_in_generate=True, output_scores=True,
            )
            torch.cuda.synchronize()
            scores = generated.scores[0]
            if not torch.isfinite(scores).all().item():
                raise ValueError('Non-finite NF4 next-token scores')
            completion = generated.sequences[0,len(probe):].tolist()
            measurements.append({'probe':label,'prompt_tokens':len(probe),'generated_tokens':len(completion),
                                 'generated_ids':completion,'wall_seconds':time.perf_counter()-start})
    save(args.output, {
        'status':'forward_only','source':weights,'config':config.to_dict(),'linear_4bit_modules':linear_count,
        'initial_free_bytes':free,'initial_total_bytes':total,'device':str(torch.cuda.get_device_properties(0)),
        'cuda_runtime':torch.version.cuda,'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
        'cuda_peak_reserved_bytes':torch.cuda.max_memory_reserved(),
        'host_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'versions':{pkg:importlib.metadata.version(pkg) for pkg in ('torch','transformers','accelerate','bitsandbytes')},
        'load_seconds':load_seconds,'probes':measurements,
    })


if __name__=='__main__':
    main()
