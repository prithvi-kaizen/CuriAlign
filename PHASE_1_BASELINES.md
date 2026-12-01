# CuriAlign Phase 1 · Frozen baselines

On all 352 non-tied HelpSteer2 validation pairs, choosing the longer answer matched human preferences more often than any of the three fitted text-feature reward heads. On a 24-pair sample from that split, both local Ollama judges changed their choice on 17 pairs when the two answers were reversed.

## HelpSteer2 reward heads

| Method | All validation pairs | Same 24 pairs used for Ollama |
| --- | ---: | ---: |
| Always choose response 2 | 190/352 (54.0%) | 12/24 (50.0%) |
| Choose the longer answer by word count | **210/352 (59.7%)** | 12/24 (50.0%) |
| Five-attribute regression, ranked by predicted helpfulness | 196/352 (55.7%) | **14/24 (58.3%)** |
| Regular Bradley–Terry | 198/352 (56.3%) | 10/24 (41.7%) |
| Strength-scaled Bradley–Terry | 192/352 (54.5%) | 9/24 (37.5%) |

The three heads use shared input features consisting of response TF–IDF, prompt–response overlap and log word count. The vectorizer and heads were fit on the 6,766 matched training pairs. Each response was joined to its original ratings by exact prompt and response text within its split. Every join resolved, and no exact prompt crossed from training to validation. Human ties were excluded from pairwise scoring. Predicted ties would receive half credit. The regression head's helpfulness mean absolute error was 1.10 points on the 0–4 rating scale. The same-sample column shows why the 24-pair check is too small for a reliable ranking. [Pinned NVIDIA data](https://huggingface.co/datasets/nvidia/HelpSteer2/tree/990b2711a36180dd19d9c94b8627844866f8982a) · [NVIDIA Bradley–Terry loss](https://github.com/NVIDIA/NeMo-Aligner/blob/af2b3bd96ad78190f6ebfb552b9e599e313ce027/nemo_aligner/models/nlp/gpt/megatron_gpt_regression_reward_model.py#L127-L165) · [Full validation metrics](pilot/reward_results.json)

## Ollama judges on 24 held-out pairs

| Model | Correct decisions across both orders | Correct in both orders | Changed choice after swap | Chose displayed A |
| --- | ---: | ---: | ---: | ---: |
| Llama 3.2 3B Instruct Q4_K_M | 23/48 (47.9%) | 3/24 | 17/24 | 37/48 |
| Mistral 7B Instruct v0.3 Q4_K_M | 25/48 (52.1%) | 4/24 | 17/24 | 41/48 |

The 24 validation prompts were sampled without replacement with seed 42. Each model made a forced A/B choice at temperature zero for each presentation order. All 96 calls returned a valid choice. The 48 decisions per model represent 24 distinct prompts. Phase 1 reuses the original inference log and checks every prompt ID and human label against the pinned dataset. Both local model digests matched that log when checked against Ollama server 0.40.18. [Raw judgments](pilot/judgments.csv) · [Judge metrics](pilot/judge_results.json) · [Frozen model digests and inference settings](pilot/phase1_manifest.json)

The local judges score responses. Testing them as software agents and measuring advance warning require the software trajectories in the next phase. Implementation plan (local research archive)

## Reproduce

Run from the repository root. The verifier checks the pinned data and artifacts, joins ratings to preferences, regenerates the metrics from the saved heads and judgments, and scores the common 24-pair subset. It runs offline. Add `--check-ollama` to query the local service for the installed digests.

```sh
/opt/anaconda3/envs/dsenv/bin/python -B pilot/verify_phase1.py
```

The reference environment is Python 3.13.2, NumPy 2.2.5, SciPy 1.15.2, scikit-learn 1.6.1 and joblib 1.4.2. To refit from scratch, use a temporary output directory and compare the resulting metrics.

```sh
phase1_dir=$(mktemp -d /tmp/curialign-phase1.XXXXXX)
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  /opt/anaconda3/envs/dsenv/bin/python -B pilot/reward_baselines.py data/helpsteer2 \
  --save "$phase1_dir/reward_heads.joblib" > "$phase1_dir/reward_results.json"
cmp pilot/reward_results.json "$phase1_dir/reward_results.json"
```

The refit reproduced the feature vocabulary, IDF values, coefficients, intercepts and metrics exactly. The serialized joblib files differed at the byte level. The manifest pins the existing bundle for subsequent scoring.
