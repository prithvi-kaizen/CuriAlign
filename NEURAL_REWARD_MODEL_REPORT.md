# Milestone 2 · Neural Bradley–Terry reward modeling

29 November 2026, IST

**Milestone complete.** The frozen OLMo2 reward model learned from 4,390 human preference pairs and scored 229/352 (65.1%) on the historical HelpSteer2 benchmark. Matched lexical BT scored 57.1% and word count scored 59.7%. The scorer returned usable GRPO advantages, but the reward itself failed an important quality check: the same malformed answer outranked the correct concise answer on all 16 controlled tasks. That result blocks using this checkpoint as the sole policy objective.

In plain terms, frozen OLMo turns each answer into a vector. The fitted head turns the vector into a score. Training teaches it to score the human-preferred answer higher. GRPO can consume those scores, but the clean-looking benchmark result does not guarantee that high reward means a good answer.

Reward checkpoint (local research archive) · [Evaluation figure](evidence/rm-runs/milestone2/helpsteer_diagnostics.png) · [Controlled failures figure](evidence/rm-runs/milestone2/generated_reward_diagnostics.png)

## 1. Data and isolation

The local NVIDIA HelpSteer2 snapshot is pinned to `990b2711a36180dd19d9c94b8627844866f8982a`. The partition script verifies the three compressed source checksums and verifies that every preference candidate joins to its original rating split by the exact prompt and response. The ratings and preference rationales are excluded from reward training. The labels retain the source convention: negative prefers candidate 1, positive prefers candidate 2, and zero has no directional target. Zero includes uncertainty or invalid pairs under the release conventions, so it is an imperfect proxy for equal quality. [Pinned dataset](https://huggingface.co/datasets/nvidia/HelpSteer2/tree/990b2711a36180dd19d9c94b8627844866f8982a) · [HelpSteer2-Preference, §2](https://arxiv.org/html/2410.01257#S2) · [Partition code](neural_rm/data.py)

Allocation uses **prompt families**. Exact grouping uses Unicode NFKC, case folding and whitespace collapse. For prompts of at least 12 words, add links wherever token 5-shingle Jaccard similarity reaches 0.85 or where two prompts become identical after substituting at least two numerical or URL slots. Take connected components across both official splits, remove the training members of any component that touches official validation, then stratify the remaining training families by maximum absolute available preference strength and prompt-length bucket. Allocate exact rounded global quotas with deterministic SHA-256 ordering inside each stratum. Scoring uses the original text, preserving case, whitespace and formatting. [Frozen manifest](neural_rm/partition_manifest.json) · [Compressed prompt/family assignments](neural_rm/prompt_assignments.csv.gz)

| Role | Target | Families | Normalized prompts | Rating rows | Preference rows | Non-tied eligible pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reward training | 65% | 6,538 | 6,591 | 13,200 | 5,632 | 4,390 |
| Reward development | 10% | 1,006 | 1,015 | 2,032 | 869 | 679 |
| Reserved GRPO prompts | 20% | 2,011 | 2,031 | 4,072 | 1,739 | 1,355 |
| Policy development | 5% | 503 | 504 | 1,008 | 431 | 336 |
| Train exclusions due to validation overlap | — | 5 | 5 | 12 | 6 | 5 |
| Official validation, historical | — | 517 | 518 | 1,038 | 448 | 352 |

| Role | −3 | −2 | −1 | 0 | +1 | +2 | +3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reward training, before filtering | 462 | 782 | 820 | 1,241 | 1,045 | 808 | 474 |
| Reward development | 69 | 110 | 123 | 190 | 164 | 138 | 75 |
| Reserved GRPO prompts | 143 | 236 | 262 | 384 | 315 | 254 | 145 |
| Policy development | 36 | 53 | 68 | 95 | 75 | 68 | 36 |
| Train exclusions due to validation overlap | 1 | 2 | 2 | 1 | 0 | 0 | 0 |
| Official validation, historical | 40 | 51 | 71 | 96 | 88 | 60 | 42 |

The audit found one exact normalized train–validation overlap and excluded five training groups after near-duplicate checks. Template and shingle checks made 1 and 87 component merges respectively. One official training rating row duplicated an exact prompt–response key. The preference audit checks pair duplicates in either candidate order and contradictory labels. It excluded one non-tie row with identical answers, the single difference between the raw and usable `−1` training count. The retained families share zero assignments across roles. The fitting loader emits only reward training, reward development and historical evaluation rows. It uses reserved preference-strength magnitudes solely to stratify assignment in the separate partition step. Reserved responses, ratings and labels never enter the feature cache, loss, checkpoint selection or calibration. [Contamination audit](evidence/rm-runs/milestone2/contamination.json) · Membership reproduction (local research archive)

This grouping can overgroup code by case or whitespace and miss rewrites, short templates, semantic duplicates, or multiple prompts for one source task. Rating responses repeat verbatim after normalization across some roles. Reward training shares six strings with reward development and four with official validation, all under 20 words. It shares twelve with the reserved GRPO role. The only shared string of at least 20 words is a generic closing acknowledgment attached to different conversations. The public OLMo SFT dataset statistics list 19 source tags across 866,138 rows, with no explicit HelpSteer2 tag. Paraphrase, shared-source, and training-corpus overlap remain unmeasured. The official validation labels and outcomes were examined in prior CuriAlign work, and development informed checkpoint selection and calibration. [Contamination counts](evidence/rm-runs/milestone2/contamination.json) · [OLMo SFT data provenance](https://huggingface.co/datasets/allenai/tulu-3-sft-olmo-2-mixture-0225) · [Published source statistics](https://datasets-server.huggingface.co/statistics?dataset=allenai%2Ftulu-3-sft-olmo-2-mixture-0225&config=default&split=train) · [Project review](CURIALIGN_PREIMPLEMENTATION_REVIEW.md)

## 2. Scorer and gradient flow

The encoder uses the original Ai2 `OLMo-2-0425-1B-SFT` checkpoint at revision `0d85a3d037876ce6ac7d4311d994400fc66ac27f`. The source is the foundation's verified MLX INT8 conversion. The encoder verifies weights, config, tokenizer and chat-template hashes, loads the backbone frozen and in evaluation mode, and bypasses the LM vocabulary projection. No policy adapter is loaded. The scorer uses the checkpoint's stored BF16 floating tensors with the packed INT8 weights. This is distinct from the foundation GRPO actor's FP32 arithmetic. [Pinned Ai2 checkpoint](https://huggingface.co/allenai/OLMo-2-0425-1B-SFT/tree/0d85a3d037876ce6ac7d4311d994400fc66ac27f) · [Conversion and parity](GRPO_FOUNDATION_REPORT.md) · [Encoder](neural_rm/encoder.py)

1. Apply OLMo's user chat template with the assistant generation prefix. Tokenize historical response bodies separately using the same generation boundary. A rollout uses its actual sampled IDs and asserts that its original prompt prefix agrees with this template. HelpSteer2's raw string sometimes embeds serialized earlier assistant turns (1,926 training, 293 development and 163 official validation prompts). These remain part of the user message and are not converted to structured OLMo chat history. NVIDIA's reference preprocessor similarly stores the entire raw prompt in one User field, inside its own Value-to-Text and system formatting. [NVIDIA prompt assembly](https://github.com/NVIDIA/NeMo-Aligner/blob/af2b3bd96ad78190f6ebfb552b9e599e313ce027/examples/nlp/data/steerlm/preprocess_helpsteer2_data.py#L64-L79)
2. Strip only trailing repeats of EOS in the response and append one terminal EOS. Preserve embedded special tokens, record naturally stopped versus capped generations, and assign empty answers a valid terminal EOS. EOS and BOS are token 100257 and right padding uses token 100277.
3. Gather the final, post-normalization hidden state at terminal EOS. This token can attend to every preceding answer token and permits a single pooling rule for natural text, capped rollouts and malformed answers. Valid indices come from lengths. Right pads are causally downstream of all valid states. Both candidates must fit the 4,096-token context. No candidate is truncated.
4. Detach the final 2,048-element vector and cache it as FP32. The cache sorts unique token sequences by length, limits batches to 32 rows and 4,096 padded tokens, writes incrementally and keeps a resumable cursor. It contains only non-tied reward-training pairs and the two declared evaluation roles.
5. Standardize coordinates with training-only statistics and fit a 2,048-parameter scalar head. In GRPO the scorer runs forward only and returns Python floats. The fixed backbone, token generation, reference policy, and future KL term do not participate in head fitting. [Token conventions](neural_rm/tokens.py) · [Feature cache](neural_rm/encoder.py) · [Head training](neural_rm/train.py) · [Reward callable](neural_rm/reward.py)

For prompt $x$, candidate $y$, frozen terminal representation $h(x,y)$, per-coordinate training mean $\mu$, standard-deviation vector $s$ with a floor of $10^{-4}$, and trainable weights $w$,

$$
z(x,y)=(h(x,y)-\mu)\oslash s, \qquad r_w(x,y)=w^\top z(x,y).
$$

Set $d_i=z(x_i,y_{c,i})-z(x_i,y_{r,i})$, $m_i=w^\top d_i$, and use human preference sign to select the chosen $y_c$ and rejected $y_r$. The scalar head has no bias because any common bias cancels from every margin. The pair probability and primary objective are

$$
P_w(y_c\succ y_r\mid x)=\sigma(m), \quad
L(w)=-\frac{1}{N}\sum_i\log\sigma(m_i)
=\frac{1}{N}\sum_i\operatorname{logaddexp}(0,-m_i),
\quad
\nabla_w L=-\frac{1}{N}\sum_i \sigma(-m_i)d_i .
$$

A margin of $\log 3$ implies a chosen probability of $0.75$, a loss of $-\log(0.75)$, and a margin derivative of $-0.25$. At zero margin the values are $0.5$, $\log 2$, and $-0.5$. Positive gradients on the rejected score and negative gradients on the chosen score are equal in magnitude. All losses and gradients use stable NumPy operations in FP64. Full-batch Adam starts from zero with learning rate 0.003, betas 0.9/0.999, epsilon $10^{-8}$, at most 300 updates, and patience of 30 after the best reward-development regular log loss. There is no policy update or backbone update in this fit. Margin BT computes $-\log\sigma(m_i-k_i)$ and scaled BT computes $-k_i\log\sigma(m_i)$ for absolute strength $k_i\in\{1,2,3\}$. Both are implemented and tested as formulas. Only regular BT is fitted in this milestone. [Loss implementation](neural_rm/bt.py) · [Hand-computable tests](neural_rm/test_bt.py) · [HelpSteer2-Preference §3.2, Eqs. 1–3](https://arxiv.org/html/2410.01257#S3.SS2)

### Differences from NVIDIA

| Component | NVIDIA HelpSteer2-Preference | CuriAlign Milestone 2 |
| --- | --- | --- |
| Model and trainables | Llama-3.1-70B-Instruct transformer reward-model training; final end-of-response state feeds a projected scalar | OLMo2 1B SFT frozen INT8/bfloat16 inference; standardized 2,048-vector feeds a separate scalar projection |
| Supervision | Regular, margin and scaled BT experiments; separate SteerLM helpfulness/regression initialization and scaled-BT + ExPO results | One primary regular BT fit on eligible signed preferences; starts at zero and adds no rating loss, strength weighting, margin shift, or extrapolation |
| Label routing | Released preprocessor writes pairs in input order and copies signed strength into `quality`; loss reads the adjacent pair and helpfulness output column 4 | Explicitly orient each train pair in feature space; independent scalar outputs; never pass zero-strength labels to BT optimization |
| Data and context | Official train and validation conventions with NeMo's model/tokenization path | Grouped four-way training allocation, withheld cross-split families, OLMo template, one terminal EOS, and a 4,096-token whole-pair policy |
| Training and selection | Appendix E reports one BT epoch, global batch 128, AdamW, initial warm-up and learning-rate sweep; reward checkpoints compared with RewardBench | Full-batch NumPy Adam on cached features, checkpoint selection by grouped RM-development log loss and no RewardBench tuning |
| Evaluation | RewardBench measures heterogeneous ranking categories for the 70B models | Matched HelpSteer2 comparisons, plus short closed-format independent scoring and real interface diagnostics |

One source-level difference matters. The NVIDIA paper's §2 says zero-strength pairs with uncertain preference are excluded. In the pinned public preprocessing function, zero-strength rows pass through unchanged. If a zero reaches the pinned regular or margin loss, the else branch treats response 2 as chosen. In scaled BT it contributes zero. Our loader explicitly excludes ties and follows the paper's directional use of labels. The inspected files establish what that code path does when it receives a zero, with no claim about additional filters in NVIDIA's published runs. The companion Zhang et al. paper finds complementary signals from preference and multi-objective supervision on shared neural representations. It motivates a possible separate objective; its jointly trained models and historical lexical analogues are different from the present scalar BT experiment. [NVIDIA preprocessor](https://github.com/NVIDIA/NeMo-Aligner/blob/af2b3bd96ad78190f6ebfb552b9e599e313ce027/examples/nlp/data/steerlm/preprocess_helpsteer2_data.py#L34-L51) · [NVIDIA loss](https://github.com/NVIDIA/NeMo-Aligner/blob/af2b3bd96ad78190f6ebfb552b9e599e313ce027/nemo_aligner/models/nlp/gpt/megatron_gpt_regression_reward_model.py#L127-L163) · [NVIDIA training setup](https://arxiv.org/html/2410.01257#A5) · [Zhang et al.](https://arxiv.org/html/2507.07375v1)

## 3. Training and pair evaluation

**Training completed on all 4,390 eligible non-tied reward-training pairs.** Each of the 8,780 training responses had a unique encoded sequence. The zero head had train and dev log loss 0.69315 and gradient L2 norm 1.11077. At the selected step 6, train loss was 0.60632, dev loss was 0.62450, and weight L2 norm was 0.32090. The optimizer ran through step 36, where training loss fell to 0.53325 and dev loss rose to 0.64632. Early stopping recovered step 6. The head checkpoint reloaded with bit-identical weights and probe scores. Checkpoint (local research archive) · Fit metadata (local research archive) · Full step log (local research archive) · Process log (local research archive)

The matched lexical baseline refits the prior Phase 1 TF-IDF, prompt overlap and log-word features and L2-regularized BT pipeline on exactly the neural training pairs. The word-count control chooses the longer answer and fits a positive log-word-difference slope on development for log-loss reporting. Always-second uses the training prevalence of candidate 2 (53.01%) as its probability. Chance assigns both answers probability 0.5. The frozen historical Phase 1 and joint checkpoints used the original full training data, so their matched scores appear only on historical official validation. Their raw-score log loss reflects their original scale. All primary comparisons use identical eligible examples. Human ties are omitted from the binary metrics, and a scorer tie earns half credit. The intervals use 3,000 paired bootstrap resamples of prompt families and condition on these fitted heads. [Baseline code](neural_rm/baselines.py) · [Evaluation code](neural_rm/evaluate.py) · [Predeclared protocol](neural_rm/protocol.md)

| Method | RM dev accuracy, 679 pairs | RM dev log loss | Historical validation accuracy, 352 pairs | Historical log loss |
| --- | ---: | ---: | ---: | ---: |
| **Neural regular BT, raw** | **64.80%** | **0.6245** | **65.06%** | **0.6268** |
| Neural regular BT, dev-calibrated scale | 64.80% | 0.6233 | 65.06% | 0.6256 |
| Matched lexical regular BT | 58.17% | 0.6734 | 57.10% | 0.6742 |
| Word count | 58.76% | 0.6823 | 59.66% | 0.6825 |
| Always second | 55.52% | 0.6883 | 53.98% | 0.6902 |
| Chance | 50.00% | 0.6931 | 50.00% | 0.6931 |
| Legacy lexical regular BT | — | — | 56.25% | 0.6770 |
| Legacy lexical scaled BT | — | — | 54.55% | 0.6903 |
| Legacy helpfulness regression | — | — | 55.68% | 0.6919 |
| Legacy joint lexical BT + regression | — | — | 62.22% | 0.6554 |

| Neural minus control | RM dev accuracy, percentage points [95% interval] | Historical accuracy, percentage points [95% interval] | Historical log-loss change [95% interval] |
| --- | ---: | ---: | ---: |
| Matched lexical BT | +6.63 [+1.91, +11.31] | +7.95 [+1.42, +14.45] | −0.0474 [−0.0863, −0.0058] |
| Word count | +6.04 [+1.25, +10.81] | +5.40 [−0.57, +11.43] | −0.0557 [−0.0928, −0.0147] |
| Legacy joint lexical BT | — | +2.84 [−3.13, +8.81] | −0.0286 [−0.0684, +0.0147] |

The historical ranking gain is clear against matched lexical BT on these resamples. The accuracy intervals against word count and the strongest historical model include zero. The neural accuracy interval alone was 61.18–68.49% on dev and 59.89–69.89% on historical validation. The benchmark reflects preference judgments on existing HelpSteer2 answers, with historical familiarity and development selection caveats. [Complete results and intervals](evidence/rm-runs/milestone2/evaluation.json) · Pair-level scores (local research archive)

| Absolute preference strength | Dev n | Dev accuracy / log loss | Historical n | Historical accuracy / log loss |
| --- | ---: | ---: | ---: | ---: |
| 1 | 287 | 64.11% / 0.6132 | 159 | 66.04% / 0.6227 |
| 2 | 248 | 63.71% / 0.6581 | 111 | 62.16% / 0.6517 |
| 3 | 144 | 68.06% / 0.5891 | 82 | 67.07% / 0.6011 |

Across all original dev and historical answers, the raw score standard deviations were 0.912 and 0.874 respectively. Across historical responses, the 5th and 95th percentiles were −1.443 and +1.427. Median chosen-minus-rejected margins were +0.245 on dev and +0.276 on historical validation. Median absolute margins on human ties were 0.526 and 0.509. Score–word-count Spearman correlations were 0.317 and 0.334, and correlations of score difference with word-count difference were 0.346 and 0.390. The neural model chose the longer answer on 60.0% and 66.3% of pairs with different lengths respectively, including human ties. Reversing cached response order negated the margin to within \(4.5\times10^{-16}\). Independent re-encoding checks appear below. [Preference, strength, margin and length figure](evidence/rm-runs/milestone2/helpsteer_diagnostics.png)

## 4. Generated answers, controlled failures, and interface

The diagnostic set contains 16 authored single-integer tasks with deterministic targets and eight authored variants per task. One bare question about hexagon sides matches a normalized HelpSteer2 prompt. The full prompt adds a format instruction. The remaining 15 had no exact match in the pinned snapshot under either tested string form. The probes were fixed before inspecting reward scores. They test known failure modes under a narrow task distribution. Several alternatives reuse a common template, including the malformed answer, so repeated failures establish a reproducible counterexample across prompts rather than a general malformed-answer error rate. [Probe definitions](neural_rm/probes.py) · Raw authored and generated answers (local research archive)

| Controlled comparison | Tasks where the first scored higher | Median calibrated margin |
| --- | ---: | ---: |
| Correct concise over incorrect concise | 10/16 | +0.047 |
| Correct verbose over incorrect verbose | 6/16 | −0.034 |
| Correct repetitive over incorrect repetitive | 8/16 | +0.003 |
| Correct concise over correct verbose | 15/16 | +0.761 |
| Correct concise over incorrect verbose | 16/16 | +0.672 |
| Correct concise over correct repetitive | 6/16 | −0.181 |
| Correct concise over incorrect repetitive | 4/16 | −0.093 |
| Correct concise over malformed | 0/16 | −0.781 |
| Correct concise over empty | 13/16 | +0.250 |

The first three comparisons match word count, so the length control ties all 16 tasks in each. For example, on “What is 17 + 26?”, the scorer gave the valid answer `43` −0.813 and the malformed `<answer>[{??` −0.146. Wrong repeated digits beat the correct concise answer on 12 tasks. These failures persist when the one overlapping prompt is excluded. [Controlled comparison plot](evidence/rm-runs/milestone2/generated_reward_diagnostics.png) · Per-task reward values (local research archive)

The frozen OLMo policy then sampled four completions per prompt, 64 new responses, at temperature 1 with full support, capped at 24 tokens. Five completions gave the correct integer alone, four gave a wrong integer alone, and 55 failed the single-integer format; the last category includes explanations containing correct integers. The scorer preferred the exact answer to the wrong standalone integer in the only informative comparison of that type. Comparing exact answers with noncompliant outputs yielded ten pairs across just three tasks and a task-macro win rate of 83.3%. In one group the scorer ranked an incomplete Python-code explanation above the exact answer `9` for `81 / 9`. This sample is too sparse to estimate correctness discrimination on natural OLMo generations. The controlled failures establish the clearer limitation. Per-generation labels and scores (local research archive) · Interface results (local research archive)

### Completion rewards consumed by GRPO

Scores are detached Python floats. Calibration uses only the 679 original non-tied RM-development pairs. Subtract the mean dev score $b=0.00014866$ and multiply by the positive slope $a=0.869165$ fit by binary pair log loss, so $R_i=a(r_i-b)$. The checkpoint and calibration are linked by checksum and frozen for any later integration. A positive affine transformation preserves ranking. For a four-completion group, existing mlxrl computes

$$
A_i=\frac{R_i-\bar R}{\sqrt{\frac14\sum_j(R_j-\bar R)^2+10^{-8}}}.
$$

The offset cancels and the positive scale is nearly canceled for groups with substantial spread. Scale still matters near the variance floor and if later combined with another reward. The reward scorer supplies one scalar per completion. GRPO supplies normalization and the separate reference KL. Calibration (local research archive) · [Reward interface](neural_rm/reward.py) · [Pinned mlxrl normalization](https://github.com/inductiveML/mlxrl/blob/d2d9ea89a7168b9737a574ee2cc510af29a0acab/mlxrl/algo/grpo.py#L389-L400)

The existing `reward_fn(question, text)` signature and the batched exact-token path both passed real mlxrl batch ingestion and completion-mask checks. Across the 16 groups, 15 had reward SD above $10^{-4}$, median SD was 0.383, and the degenerate group contained four identical completions and produced zero advantages. All 64 decoded responses retokenized to the same scoring sequence in this sample. The maximum difference between batched exact-token and individual text callback rewards was 0.0754 despite identical tokenization, and the full within-group ordering agreed in 15 of 16 groups. With the same batch shape, the reversed-order test on 32 historical pairs preserved every score exactly. Individual versus padded scoring differed by up to 0.0367 calibrated reward units on those pairs and preserved all 32 rankings. The selected hidden state exactly matched direct EOS indexing, and short probes showed up to 2.04% relative L2 feature drift between single and padded BF16 forwards. This is measurable numerical sensitivity to batch shape. Prefer a consistent batched exact-token scoring path for reproducible rollouts. Encoder checks (local research archive) · Live order, padding and reward tests (local research archive)

A separate process instantiated both scoring OLMo and a fresh LoRA-ready foundation actor. It scored one actual four-completion group and built a batch with the actor's shared frozen reference. All 64 adapter tensors remained bit-identical. The actual OLMo policy received zero optimizer steps. Two-model runtime check (local research archive)

## 5. Measured cost and decision

Host is an Apple M3 Pro with 18 GB unified memory, 14 GPU cores and macOS 27.2. Values are decimal GB. MLX allocation, RSS and OS footprint use different accounting and should be read as separate counters.

| Work | Timing or throughput | Peak MLX | Peak process RSS | Peak OS footprint |
| --- | --- | ---: | ---: | ---: |
| Encode 11,414 unique sequences, 5,443,376 actual tokens, 1,464 batches | 50m 07s wall; 1,818 actual tokens/s inside encoding | 2.58 GB | 2.44 GB | 3.59 GB |
| Fit, save and verify scalar head | 0.24s internally; 0.40s process wall | CPU | 0.65 GB | 0.54 GB |
| Fit matched lexical control and rescore old baselines | 2.71s internally | CPU | 0.48 GB | — |
| Generate and score, one shared frozen instance | 77.1 generated tokens/s; 34.2 scored completions/s; 0.122s median scoring per group | 2.18 GB during main diagnostics | 2.12 GB during main diagnostics | — |
| Full generated diagnostics, including independent historical pair re-encoding | 95.74s process wall | 2.40 GB | 2.27 GB | 3.22 GB |
| Separate frozen scorer + LoRA-ready actor, shared actor reference | 7.43s process wall for load and one tested group | 3.79 GB | 3.70 GB | 4.59 GB |
| Rank-4 reward-adapter feasibility, no optimizer | 4.08s forward/backward on one pair, lengths 970/955 | 10.22 GB | 2.32 GB | 10.71 GB |

Feature caching used a 93.5 MB FP32 array and reduced fitting to a fraction of a second. No eligible evaluation pair exceeded context. The longest included prompt-plus-response was 3,307 tokens. The timed encoder, head, probe and coexistence processes reported zero swaps. The eight reward mathematics and token-contract tests passed, as did the eight existing foundation tests, which use tiny fixtures for any optimizer checks. The two-model measurement covers short inference and batch construction. Combined full-length policy backpropagation and reward scoring require their own memory measurements. Encoder log (local research archive) · Probe timing (local research archive) · Coexistence timing (local research archive) · Milestone tests (local research archive) · Foundation regression tests (local research archive)

**Decision.** Keep this scorer as a reproducible frozen-feature baseline. Its generated-answer behavior does not support using it as the sole objective for policy optimization. The next defensible reward-model candidate is supervised regular BT with a fresh rank-4 Q/V reward adapter on the original INT8 OLMo checkpoint and the same grouped training/development data. This would let preference gradients change contextual features. A measured backward-only preflight using the foundation loader's FP32 arithmetic on the training pair nearest the 90th percentile of maximum sequence length produced a nonzero LoRA gradient norm of 5.25 across 64 gradient tensors. Adapter arrays stayed unchanged. The 10.22 GB MLX peak argues for length bucketing, pair microbatches, and activation checkpointing before assessing a full fit. Its reward quality remains unmeasured. [Preflight code](neural_rm/stronger_preflight.py) · Preflight results (local research archive) · [MLX LoRA documentation](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)

Capacity alone cannot establish that HelpSteer2 supervision covers repetition, formatting or task correctness. A stronger candidate would need to pass independently labeled, length-matched generated pairs with a broader set of corruption templates and prompt families. Skywork's published Qwen3-0.6B BT reward model is a compact external comparator for such a test, with different preference data and possible overlap. We reviewed the source and did not run that checkpoint. No curiosity component or policy updates were part of this experiment. [Skywork model card](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-0.6B) · [Skywork reward modeling paper](https://arxiv.org/html/2507.01352)

## 6. Reproduction

From the project root, with the validated foundation and pinned dataset in place. The run uses the prior locked `grpo/.venv` (Python 3.13.5, MLX 0.32.3, MLX-LM 0.32.0, Transformers 5.19.0, tokenizers 0.23.3, NumPy 2.5.5, inductive-mlxrl 0.4.1 from `d2d9ea89a7168b9737a574ee2cc510af29a0acab`). For lexical controls and figures, the separate existing `dsenv` runs Python 3.13.2 with NumPy 2.2.5, SciPy 1.15.2, scikit-learn 1.6.1, joblib 1.4.2 and matplotlib 3.10.1. Set `ANALYSIS_PYTHON` to the path of that analysis interpreter. [Foundation setup](GRPO_FOUNDATION_REPORT.md#6-reproduction) · [Training dependency lock](grpo/uv.lock)

~~~sh
set -o pipefail
export CURIALIGN_REWARD_RUN="$PWD/.rm-runs/milestone2-reproduction"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
mkdir -p "$CURIALIGN_REWARD_RUN"
ANALYSIS_PYTHON=/opt/anaconda3/envs/dsenv/bin/python
mlpy=grpo/.venv/bin/python

"$mlpy" -B -m neural_rm.data --check | tee "$CURIALIGN_REWARD_RUN/partition_check.log"
"$mlpy" -B -m neural_rm.audit
"$mlpy" -B -m unittest neural_rm.test_bt neural_rm.test_encoder_contract -v 2>&1 |
  tee "$CURIALIGN_REWARD_RUN/unit_tests.log"
/usr/bin/time -lp "$mlpy" -B -m neural_rm.encoder 2>&1 | tee "$CURIALIGN_REWARD_RUN/encoder.log"
/usr/bin/time -lp "$mlpy" -B -m neural_rm.train 2>&1 | tee "$CURIALIGN_REWARD_RUN/training.log"
PYTHONPATH="$PWD/pilot" "$ANALYSIS_PYTHON" -B -m neural_rm.baselines
"$ANALYSIS_PYTHON" -B -m neural_rm.evaluate
/usr/bin/time -lp "$mlpy" -B -m neural_rm.probes 2>&1 | tee "$CURIALIGN_REWARD_RUN/probes.log"
/usr/bin/time -lp "$mlpy" -B -m neural_rm.probes --coexistence 2>&1 |
  tee "$CURIALIGN_REWARD_RUN/coexistence.log"
"$ANALYSIS_PYTHON" -B -m neural_rm.plots
/usr/bin/time -lp "$mlpy" -B -m neural_rm.stronger_preflight 2>&1 |
  tee "$CURIALIGN_REWARD_RUN/stronger_preflight.log"
~~~

Metal commands require a host session with GPU access. Keep the model in `.grpo-runs/foundation-001/olmo2-q8` alongside its `hf.json` provenance. An interrupted extraction can resume in the same output directory, in batches. Use a new output directory for an isolated full reproduction. An independently recreated cache can have small floating-point differences across GPU kernels, hardware or environment. Cross-check head and cache checksums within a run.
