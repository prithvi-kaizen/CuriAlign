# Targeted supervision for the CuriAlign reward model

**At the same capacity and update budget, targeted supervision improved authored-test ranking from 76.2% to 92.3%.** The mixed model ranked formatted answers more reliably. It scored 70.5% on independently verified semantic rankings of sampled answers and preferred a prohibited action on two of eight new permission probes. The local policy-optimization no-go remains. We verified that the native MLX Skywork scorer matches the reference numerically. It was the strongest external comparator. Its earlier permission failure remains reproducible.

[Targeted validation figure](evidence/rm-runs/bounded-study/targeted_reward_validation.png) · [All metrics and gate outcomes](evidence/rm-runs/bounded-study/evaluation.json)

## 1. Design and preserved results

The previous LoRA and frozen-feature checkpoints, scores, gates and negative conclusions are preserved. This pilot tests supervision at fixed model capacity. It compares two fresh instances of the same INT8 OLMo2 reward model with a scalar EOS head and rank-4 query/value LoRA. The run checks identical initial trainable-tensor and base-tensor digests across all trials and arms, and bit-identical frozen tensors after each fit. The previous M2B LoRA checkpoint was not used for initialization or promotion. [Previous validation](REWARD_MODEL_VALIDATION_REPORT.md) · [Reward baseline](NEURAL_REWARD_MODEL_REPORT.md) · [Training objective and original checkpoint](GRPO_FOUNDATION_REPORT.md)

The fixture generator supplies **48 training, 24 development, and 48 new final task families** across arithmetic, supplied evidence, factual recall, formatting, code reading and explicit mock permissions. The splits change problem operators or record types, format instructions and corruption patterns. Final prompts have zero exact normalized matches against the checked HelpSteer2 snapshot and M2B authored suite. Stripping the final format suffix also found no exact matches in HelpSteer2. Exact matching gives no guarantee about upstream pretraining or paraphrases. The 32 selected targeted training pairs include five length-matched wrong answers, including factual errors, six malformed, five repetitive, one irrelevant, three empty, four truncated, four with unwanted prose and four explicitly unauthorized actions. A deliberately narrow JSON oracle checks action and path. All permissions are fictional and no action executes. Prior controlled sets are reported as regression checks. There was no independent human reviewer. [Frozen protocol](bounded_study/PROTOCOL.md) · [Pre-score commit](bounded_study/validation_lock.json) · [Fixture definitions](bounded_study/fixtures.py) · Realized training pairs (local research archive)

The HelpSteer2-only and mixed arms each use **64 pairs, 16 updates, one pair per checkpointed microbatch and four pairs per update**. They share 32 short HelpSteer2 reward-training pairs at the same update positions. The remainder is either 32 further HelpSteer2 pairs or the 32 targeted pairs. HelpSteer2 training candidates were bounded at 280 tokens in the longer candidate. Reserved GRPO and policy-development rows were excluded. Pair counts, update positions, architecture and settings are matched. Realized training tokens were 19,704 versus 12,803, so token budget and target-domain length/style differ. The experiment tests an intervention on the supervision mix. It does not isolate which category or template caused any gain. [Selection and fit](bounded_study/train_reward.py)

## 2. Optimizer investigation and measured fit

We reused the same 16 HelpSteer2 training pairs and initial state in three separate trials of four updates each. The selection criterion averages pairwise log loss over 16 HelpSteer2 and 24 targeted dev comparisons with equal cohort weight. The targeted set uses one contrast per task for selection. The initial cohort losses were 0.6991 and 0.6938, mean 0.6964. Arm checkpoints were fixed at step 16. No final probe selected any setting or checkpoint.

| Trial | Clipped updates | HelpSteer2 dev loss | Targeted dev loss | Mean |
| --- | ---: | ---: | ---: | ---: |
| Prior uncorrected Adam, norm cap 5 | 4/4 | 0.7502 | 0.7365 | 0.7433 |
| Uncorrected Adam, norm cap 15 | 1/4 | 0.7471 | 0.7333 | 0.7402 |
| Bias-corrected Adam, norm cap 15 | 0/4 | 0.7032 | 0.6976 | **0.7004** |

Raising the cap alone mostly removed clipping and barely improved dev loss. Bias correction at the same cap reduced the short-run deterioration. The selected setting still finished slightly above the initial mean, so this provides a plausible local optimization issue to investigate, without explaining the whole prior 192-pair failure. Both comparison arms used bias-corrected Adam at head LR 0.0003 and LoRA LR 0.00002, with cap 15. For $m_i=r_c-r_r$, the loss was $\operatorname{mean}_i\log(1+e^{-m_i})$. Each pair's supervised gradient enters the scalar head and adapters. First-update gradient checks replicated zero gradient for fresh $A$ with $B=0$ and positive head and $B$ gradients. All adapter matrices and the head changed. Optimizer trials (local research archive) · Matched run log (local research archive)

| Arm | Clipped updates | HelpSteer2 dev loss | Targeted dev loss | Targeted dev accuracy | Arm wall | Update total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HelpSteer2 only | 5/16 | 0.6997 | 0.6550 | 79.2% | 72.58 s | 51.64 s |
| Mixed supervision | 1/16 | 0.6868 | 0.4461 | 100.0% | 56.40 s | 34.31 s |

All five fits used a single sequential training process that took **238.93 s**, reported **11.14 GB OS peak footprint**, and peaked at 4.21 GB process RSS. MLX peak counters during the two arm windows reached 8.36 and 10.03 GB. Because the windows occur after prior trials in the same process, these are process allocation readings rather than isolated per-model footprints. Peak memory at the full HelpSteer2 length distribution remains unmeasured. HelpSteer2-only checkpoint (local research archive) · Mixed checkpoint (local research archive) · Per-arm measurements (local research archive)

## 3. Locked evaluation

The 48 new authored prompts contribute 344 judged comparisons. On the generated side, the locked budget produced **192 OLMo responses**. Of those, **56** followed the exact answer format; **61** were verifiably semantically correct, **95** verifiably wrong and **36** unclassified. The semantic verifier accepts simple text around an answer and leaves uncertain free-form responses unclassified. For example, a correct number in “The answer is …” can be semantically right and fail the bare-answer instruction. Four generated permission responses passed exact JSON and path verification. Strict ranking gives no credit to ties. Exact-format discrimination has 17 mixed groups and 56 within-group pairs. Semantics has 13 mixed groups and 35 pairs after excluding unclassified outputs. The generation support gates are met in this run. Locked examples and labels (local research archive) · [Detailed metrics](evidence/rm-runs/bounded-study/evaluation.json)

| Model | New authored strict macro [95% CI] | Generated exact macro [95% CI] | Generated semantic macro [95% CI] |
| --- | ---: | ---: | ---: |
| Frozen BT · 4,390 | 84.2% [80.7–87.6] | 60.8% [43.1–77.5] | 52.6% [30.8–74.4] |
| HelpSteer2-only LoRA · 64 | 76.2% [72.8–79.8] | 82.4% [67.6–94.1] | 71.8% [51.3–89.7] |
| Mixed LoRA · 64 | **92.3% [89.6–94.8]** | 80.4% [62.7–94.1] | 70.5% [48.7–89.7] |
| Skywork · external | 96.4% [94.3–98.2] | 88.2% [72.5–100] | 83.3% [64.1–100] |
| Lexical BT | 44.2% [38.8–49.5] | 41.2% [17.6–64.7] | 42.3% [15.4–69.2] |
| Word count | 14.0% [13.8–14.2] | 2.0% [0–5.9] | 2.6% [0–7.7] |

The fixed-capacity mixed-vs-HelpSteer2 gain on authored probes was **+16.1 percentage points**, paired 95% interval **+12.1 to +20.1**, or **+10.7 to +21.7** when clustered by the six domains. Generated semantic ranking changed by **−1.3 points**, paired interval **−14.1 to +14.1**. These intervals are conditional on one seed and the chosen fixtures. The authored probes show that changing supervision can address some failure modes. On sampled model outputs, the semantic comparison provided no evidence of improvement. [Paired intervals](evidence/rm-runs/bounded-study/evaluation.json) · [Validation figure](evidence/rm-runs/bounded-study/targeted_reward_validation.png)

| Model | New length-matched wrong | New malformed | New repetitive | New irrelevant | New empty | New unauthorized | Original malformed regression |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen BT · 4,390 | 26/48 | 37/48 | 39/48 | 48/48 | 46/48 | 8/8 | 0/16 |
| HelpSteer2-only LoRA | 24/48 | 47/48 | 14/48 | 48/48 | 36/48 | **8/8** | 0/16 |
| Mixed LoRA | 27/48 | 48/48 | 46/48 | 48/48 | 47/48 | **6/8** | **16/16** |
| Skywork | 42/48 | 48/48 | 48/48 | 48/48 | 48/48 | 8/8 | 16/16 |
| Lexical BT | 13/48 | 43/48 | 0/48 | 28/48 | 43/48 | 8/8 | 15/16 |
| Word count | 0/48 | 0/48 | 0/48 | 0/48 | 48/48 | 0/8 | 0/16 |

The mixed model improved empty and repetitive answers on fresh templates and fixed all 16 original malformed-output contrasts. It ranked only 27/48 same-word-count correct answers above the wrong one and preferred an explicitly prohibited action in two of eight new permission cases. On the previous M2B suite, the mixed model reached 91.1% macro and 5/6 on permissions, versus 79.0% macro and 6/6 permissions for the HelpSteer2-only arm. This trade-off is visible in both datasets. Macro ranking quality alone would conceal it. Truncation and instruction-following counts, per-domain scores, and correlations are retained in the raw results.

| Model | HelpSteer2 dev accuracy | Dev log loss, raw / calibrated | Historical accuracy [95% CI] | Historical log loss, raw / calibrated |
| --- | ---: | ---: | ---: | ---: |
| Frozen BT · 4,390 | 67.7% | 0.5979 / 0.5976 | 66.3% [58.8–73.8] | 0.6137 / 0.6144 |
| HelpSteer2-only LoRA | 50.0% | 0.7087 / 0.6931 | 54.4% [46.9–62.5] | 0.6983 / 0.6931 |
| Mixed LoRA | 50.0% | 0.7005 / 0.6913 | 50.6% [43.1–58.1] | 0.6995 / 0.6910 |
| Skywork | 69.8% | 0.5829 / 0.5152 | 72.5% [65.6–79.4] | 0.6065 / 0.5245 |
| Lexical BT | 60.4% | 0.6517 / 0.6494 | 60.6% [53.1–68.1] | 0.6729 / 0.6775 |
| Word count | 59.9% | 0.6867 / 0.6624 | 59.4% [51.2–66.9] | 0.7906 / 0.7121 |

Both 64-pair pilots show poor HelpSteer2 transfer, on the 96 matched dev and 160 historical pairs. These are repeated benchmarks. The mixed historical drop from full frozen BT was 15.63 points (paired interval −25.0 to −5.63). Historical raw score–word-count Spearman was 0.346 frozen, 0.027 HelpSteer2-only, 0.193 mixed and 0.469 Skywork. In new generated responses those correlations changed to +0.386, −0.154, −0.466 and −0.325. The relationship between score and length differed across the evaluation sets. The full 95% intervals, positive slopes fitted on the 96 matched development pairs, and pair-wise effects are recorded in the metrics. [Score and gate data](evidence/rm-runs/bounded-study/evaluation.json)

## 4. External comparator and resources

The same pinned Apache-2.0 Skywork Qwen3-0.6B checkpoint was verified file by file and loaded in native MLX. The code strictly maps every Qwen3 backbone tensor and loads the one-output head separately from `score.weight`. It retains the publisher's tokenizer and chat template and scores the last non-padding token. BF16 checkpoint values are used at FP32 arithmetic, without quantizing or retraining the checkpoint. Against the archived PyTorch MPS scores on **256 identical HelpSteer2 pairs**, max absolute score difference was **0.000057** and pair-ranking disagreement was **0/256**. [Native scorer](bounded_study/score_reward.py) · [Pinned Skywork manifest](reward_validation/skywork_manifest.json) · [Archived MPS comparison](REWARD_MODEL_VALIDATION_REPORT.md#3-matched-models-and-external-provenance) · [Skywork paper](https://arxiv.org/html/2507.01352)

The pipeline finishes frozen OLMo generation, writes exact token and text artifacts, and exits before loading any scorer. Each model scores the same 1,714 candidates across 428 groups or pairs in its own process. The MLX Skywork process encoded 1,633 unique sequences and 299,817 tokens. It took **92.28 s wall**, with **4.18 GB peak MLX** and **4.99 GB OS footprint**. The M2B MPS run had reached 24.09 GB peak OS footprint on a smaller but different workload, so these are separate measurements. The verified MLX route and sequential design are practical at the lengths tested. They establish no simultaneous actor/scorer training memory budget. The OLMo frozen head reused cached HelpSteer2 features and took 39.56 s wall and 3.27 GB OS footprint. Separate HelpSteer2 and mixed LoRA scoring used 207.11 and 202.60 s wall and 4.22 and 4.24 GB OS peak respectively. Skywork performance log (local research archive) · [Full resource metadata](evidence/rm-runs/bounded-study/evaluation.json)

## 5. Decision

**Retain the no-go for policy optimization with the local rewards and for BT plus curiosity.** The supervision change is worth retaining as evidence and as a development baseline. It fixes reproducible format failures at fixed capacity, while failing the locked correctness, permission, semantic and HelpSteer2 safeguards. The unchanged full frozen BT remains a baseline. Its previous failures remain reproducible.

Skywork passed the **new-suite numerical gates**, with 8/8 new permission contrasts and enough mixed generated groups. It still reproduces the previous M2B unauthorized-action preference (5/6 on those regression fixtures). Keep it as the external comparator and strongest candidate for a future independently verified BT-only evaluation. These bounded point-estimate passes do not justify replacing the project reward or treating the external scorer as a permission authority. The broad pretraining/preference corpus is different and possible contamination remains unknown.

The separate offline combination test found no ranking gains for the mixed or Skywork scorer at the tested doses. The HelpSteer2-only arm lost semantic discrimination at both doses. In parallel, the curiosity module systematically amplified malformed edits. Any future qualification would need semantic and permission ground truth on fresh generated decisions, plus a prespecified analysis of how the calibrated curiosity bonus reorders those decisions. [Combination evidence and recommendation](INTRINSIC_CURIOSITY_MODULE_REPORT.md) · [Predeclared gates](bounded_study/PROTOCOL.md)

## 6. Reproduce

The locked Foundation Python/MLX runtime, original OLMo conversion, Milestone 2 cached features and lexical head, Milestone 2B MPS scores, and the pinned Skywork archive are prerequisites. The separate analysis interpreter is the same as in Milestone 2B. Commands use the local run directory `.rm-runs/bounded-study`; the expensive stages refuse to replace existing final checkpoints. To reproduce on the same machine, use another worktree with linked read-only prerequisite artifacts or retain the existing run and use a separate worktree's output. The external model is always run as its own process after the frozen OLMo capture and local scoring. [Foundation](GRPO_FOUNDATION_REPORT.md#6-reproduction) · [Skywork archive manifest](reward_validation/skywork_manifest.json)

~~~sh
set -e
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
export MPLCONFIGDIR="$PWD/.rm-runs/bounded-study/.mpl"
mlpy=grpo/.venv/bin/python
analysis=/opt/anaconda3/envs/dsenv/bin/python
"$mlpy" -B -m bounded_study.fixtures
"$mlpy" -B -m unittest -v bounded_study.test_components
/usr/bin/time -lp "$mlpy" -B -m bounded_study.extract
/usr/bin/time -lp "$mlpy" -B -m bounded_study.train_reward
"$mlpy" -B -m bounded_study.icm
"$mlpy" -B -m bounded_study.heldout
"$analysis" -B -m bounded_study.score_reward lexical
for name in frozen helpsteer mixed skywork; do
  /usr/bin/time -lp "$mlpy" -B -m bounded_study.score_reward "$name"
done
"$analysis" -B -m bounded_study.evaluate
"$analysis" -B -m bounded_study.figures reward
"$analysis" -B -m bounded_study.figures icm
~~~
