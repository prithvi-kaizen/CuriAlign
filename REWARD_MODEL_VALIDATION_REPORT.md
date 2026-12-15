# Milestone 2B · Reward model strengthening and validation

29 November 2026, IST

**Both BT-only and curiosity-driven GRPO remain no-go.** The 192-pair LoRA reward fit completed 48 updates and passed the hardware and gradient checks. It improved some failure diagnostics against an equal-budget frozen head, but ranked the correct answer above a length-matched wrong answer on only 19/36 new tasks. Skywork was the strongest external diagnostic at 98.1% task-macro ranking on the new probes. It still preferred an explicitly unauthorized action on one of six tasks, and only four generated prompt groups had both valid and invalid answers, below the prespecified minimum of eight.

Trained LoRA checkpoint (local research archive) · [Controlled failure figure](evidence/rm-runs/milestone2b/controlled_failures.png) · [Full numerical results](evidence/rm-runs/milestone2b/metrics.json)

## 1. Frozen data and decision protocol

The original verified INT8 OLMo-2-0425-1B-SFT checkpoint, Milestone 2 scorer and all prior artifacts were preserved. The HelpSteer2 snapshot and 65/10/20/5 prompt-family partition are the same as in Milestone 2. This pilot draws 192 non-tied reward-training pairs in five length buckets with quotas 28/72/64/20/8 and proportional signed-strength strata within each bucket. The pair length is the longer of the two prompt-plus-completion sequences. Both candidates must fit within 1,536 tokens. An entire pair is excluded from the pilot candidate pool when it exceeds this cap. The 48 reward-development selection pairs and 96 matched reward-development evaluation pairs use different prompt families. A fixed 160-pair sample of the previously examined official validation split is a historical comparison. The evaluation samples stratify signed preference strength. Reserved GRPO and policy-development labels, prompts, and responses are outside the reward fit. [Milestone 2 split](neural_rm/partition_manifest.json) · [Pair-selection source](reward_validation/design.py) · Concrete pair IDs (local research archive) · [Milestone 2 evidence](NEURAL_REWARD_MODEL_REPORT.md)

The controlled evaluation contains the original 16 regression tasks, 12 new authored development tasks and 36 new authored final tasks, with distinct prompt text and development/final corruption patterns. The new prompts cover arithmetic, supplied evidence, facts, exact formatting, simple code reading, and mock software actions with explicit permissions. Strict text or JSON checks supply the expected label. Every incorrect length-matched answer has the same whitespace-token word count as its correct comparison. Some alternatives are correct in substance but fail the prompt's output format. The permission label checks exact action and path against the fixture. No command or filesystem action is executed. The final questions have zero exact normalized matches in the pinned HelpSteer2 prompts with or without the added output-format suffix. The fixtures were authored for this run without external human review. Exact matching does not establish decontamination against paraphrases or upstream training corpora. [Locked probes](reward_validation/probes.json) · [Verifier](reward_validation/examples.py) · [Milestone 2 methodological review](CURIALIGN_PREIMPLEMENTATION_REVIEW.md)

The acceptance protocol and its input hashes were committed as `a29ac2e` before scoring the final examples. A BT-only go requires at least 80% strict task-macro wins on the new set, 75% on length-matched incorrect answers, 90% separately against malformed, empty and explicitly unauthorized outputs, 80% against repetition, and at least 14/16 on the old malformed contrast. It also requires at least eight informative generated groups and at least 75% task-macro validity ranking on those groups. A ranking drop greater than five percentage points below frozen BT on both HelpSteer2 matched splits blocks promotion. These are pilot decision criteria. The sample size and corruption design do not support broad safety assurance. Curiosity-driven GRPO also requires a validated independent quality and permission outcome and evidence about how combining the rewards changes rankings. [Protocol and exact thresholds](reward_validation/PROTOCOL.md) · [Frozen hashes](reward_validation/validation_lock.json)

## 2. Training and gradient flow

Let $h_{\phi_0,A,B}(x,y)$ be the final normalized contextual vector at the response EOS. The OLMo INT8 base $\phi_0$ is frozen. Each of the 16 blocks has fresh rank-4 adapters on its query and value projections, with scale 8, no dropout, and initial $B=0$:

$$
W_q' x = W_q x + 8 B_q A_q x, \qquad
W_v' x = W_v x + 8 B_v A_v x.
$$

The response follows the foundation's chat prefix and receives one terminal EOS. EOS pooling uses the last valid position calculated from lengths, with right padding beyond it. The new scalar head has no bias. Its 2,048 weights start from a small zero-mean normal draw with standard deviation 0.002. A nonzero initial head allows the preference gradient to reach $B$ on the first update. With $B=0$, the first gradient into $A$ is zero. Once $B$ changes, both factors can learn. The stored MLX base weights retain packed INT8 format and the training floating-point path uses FP32. [Implementation](reward_validation/lora.py) · [Foundation and pinned model](GRPO_FOUNDATION_REPORT.md) · [Pinned adapter helper](https://github.com/inductiveML/mlxrl/blob/d2d9ea89a7168b9737a574ee2cc510af29a0acab/mlxrl/policy/model.py#L138-L188)

$$
r(x,y)=w^\top h_{\phi_0,A,B}(x,y),\qquad
m_i=r(x_i,y_{c,i})-r(x_i,y_{r,i}),\qquad
L=\frac{1}{N}\sum_i \log(1+e^{-m_i}).
$$

The implemented loss uses stable `logaddexp(0,-m)`. For one pair, the chosen and rejected score derivatives are $-\sigma(-m)$ and $+\sigma(-m)$, so the head gradient is $-\sigma(-m)(h_c-h_r)$. The gradient also flows through the EOS states to the LoRA leaves. The supervised RM objective uses a shared scalar head on both candidates. It contains no reference KL or policy objective. [Mathematical tests](reward_validation/test_contract.py) · [HelpSteer2-Preference, regular BT](https://arxiv.org/html/2410.01257#S3.SS2)

The checkpointed 20-pair preflight restarted separately from the subsequent 192-pair pilot. Each microbatch is one pair; two candidates share a padded input. Each optimizer update averages the four complete pair gradients at unchanged parameters and materializes each before moving to the next microbatch. This preserves the pair-mean objective. Apple MLX-LM's checkpoint helper rematerializes each block in backward. The two Adam learning rates are $3\times10^{-4}$ for the head and $2\times10^{-5}$ for LoRA. Global gradient clipping is 5. The four-pair updates group examples from the same length bucket and the bucket schedule is shuffled with a fixed seed. Checkpoint selection compares trained steps 24 and 48 using the 48 reward-development pairs. The untrained initialization is reported for diagnosis. The final checkpoint contains the 64 adapter tensors and scalar-head weight, independently of all policy adapters. [Pilot schedule and training](reward_validation/lora.py) · [MLX-LM checkpoint support](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)

### Measured optimization and hardware

The 192-pair pilot completed **48 optimizer updates** with finite losses and gradients. Gradient L2 norms (head, $A$, $B$) were (12.204, 0, 0.510) on the first step and (12.043, 0.023, 1.107) on the second. The selected checkpoint changed all 65 trainable tensors (526,336 scalars), with maximum absolute changes 0.03085 for the head, 0.00355 for LoRA $A$, and 0.00397 for LoRA $B$. The frozen tensor digest was identical before and after fitting and reload. Reload recovered the exact development metrics. The selected checkpoint's SHA-256 is `20e91855f26f70c66ed7da60c4f30847a5a337e5f68e87b7d3aed07538f76f75`. The optimizer used the pinned MLX Adam defaults for betas 0.9/0.999, epsilon $10^{-8}$ and no bias correction or weight decay. Clipping activated on all 48 updates, so this pilot gives limited evidence about the optimization regime. Checkpoint (local research archive) · Fit metadata (local research archive) · Step-by-step trace (local research archive) · Training plot (local research archive)

| Checkpoint | Selection accuracy (48 pairs) | Selection log loss |
| --- | ---: | ---: |
| Step 0, untrained | 52.08% | 0.7004 |
| Step 24 | 47.92% | 0.7584 |
| Step 48, selected among trained checkpoints | 52.08% | 0.7572 |

Neither trained checkpoint improved on initialization on the selection set. The first and last eight training updates had median loss 0.785 and 0.821 on different pairs. Those losses describe stability across batches. Use the fixed selection set to compare accuracy and loss across checkpoints. The pilot verified that gradients reached the intended parameters and measured the cost of training. This particular optimizer run did not improve the selection scores. Training process log (local research archive)

| Longest sequence in pair | Pairs | Median update wall (range) | Peak MLX | Actual tokens/s | Pairs/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| ≤256 | 28 | 3.91 s (1.39–4.29) | 3.15 GB | 379.0 | 1.16 |
| 257–512 | 72 | 6.86 s (5.21–9.48) | 3.37 GB | 372.9 | 0.57 |
| 513–896 | 64 | 12.22 s (9.26–16.97) | 3.70 GB | 368.6 | 0.32 |
| 897–1,280 | 20 | 19.71 s (17.54–22.85) | 3.97 GB | 340.0 | 0.20 |
| 1,281–1,536 | 8 | 27.30 s (25.93–28.67) | 4.49 GB | 325.0 | 0.15 |

One update covers four pairs. The Adam/norm/clip portion was about 5.6–6.6 ms per bucket on median, with the forward/backward microbatches accounting for most of the time. The preflight took 96.90 s and the main pilot took **658.87 s**, with peak process RSS 2.41 GB and peak OS footprint 5.24 GB. No swaps were reported. Memory and timing are from the Apple M3 Pro, 18 GB unified memory, macOS 27.2. MLX, RSS, and OS footprint measure different quantities. The two long-bucket steps give a limited timing sample. Feasibility log (local research archive) · Aggregated hardware measurements (local research archive)

A one-pass extrapolation from bucket median update times is **3 h 04 min for the 4,352 pairs within the cap**, excluding evaluation, retries, and the 38 pairs above 1,536 tokens. There is memory headroom at tested lengths. Longer examples and long-duration performance require separate measurements. The measured quality here does not justify spending the estimated full-pass budget. [Cost calculation](reward_validation/diagnostics.py)

## 3. Matched models and external provenance

The evaluation uses the same raw prompt and response texts for six local comparators and Skywork if verified. Frozen BT and lexical BT trained on 4,390 examples are the preserved Milestone 2 baselines. The same-budget controls refit a regular-BT frozen-feature head and regular-BT lexical TF-IDF weights on the exact 192 pilot pairs. The frozen linear control selects its head on the same 48 selection examples. Differences in optimization, initialization, arithmetic and feature standardization mean the comparison does not strictly isolate model capacity. The length control uses $\log(1+\text{words})$. [Scorer code](reward_validation/scorers.py) · [Matched baseline training](NEURAL_REWARD_MODEL_REPORT.md#3-training-and-pair-evaluation)

Skywork-Reward-V2-Qwen3-0.6B was pinned to Hugging Face revision `8c14a4e9e6321deaf572544339b16b8d6bbe8886`, with the Apache-2.0 release license and model SHA-256 `3d69b6b2547da609fabfe9fe21bf7f860bf7ceb5e0bb0a06fcf45005b7076988`. The publisher describes a much larger preference mixture curated by humans and LLMs. Skywork therefore provides an external comparison with different training data. The actual example-level overlap with HelpSteer2 and the source models' training data is unknown. Scoring follows the publisher's user-and-assistant template, optional duplicate-BOS removal and raw one-dimensional classification logit from Qwen3. A larger logit is the more positive reward. Models are compared by margins within each prompt. Absolute neural, lexical and external reward scales are different. [Pinned publisher model card](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-0.6B/tree/8c14a4e9e6321deaf572544339b16b8d6bbe8886) · [Source and file digests](reward_validation/skywork_manifest.json) · [Skywork paper](https://arxiv.org/html/2507.01352)

All 10 downloaded files matched the pinned manifest. The 1.192 GB BF16 weight archive loaded completely in Transformers and was evaluated in FP32 with PyTorch MPS and SDPA. The classifier output matched a direct gather at the last non-pad token. That token was the template's final newline (198) on each of the four parity sequences. The maximum absolute CPU–MPS difference was $4.28\times10^{-5}$, padding error was $3.27\times10^{-5}$, and reversing the order preserved scores exactly on those fixtures. [Scoring and file verification](reward_validation/skywork.py) · Measured CPU/MPS parity (local research archive)

The initial 16-row, 4,096-padded-token batch policy ran out of MPS memory in the longer tail. A retry with at most eight rows, 2,048 padded tokens, a quadratic attention budget and periodic cache release scored all 1,085 distinct sequences. The run processed 270,712 tokens in 144.44 s of scoring, with 153.92 s process wall. It reached 22.02 GB sampled MPS driver allocation, 4.05 GB process RSS, and 24.09 GB peak OS footprint. These counters differ from physical resident RAM and are not additive. No swaps were reported by the timed process. Skywork ran by itself on this Mac with the smaller batches and still put substantial pressure on memory. It provides no basis for assuming Skywork can share the machine with an actor and training activations. Download log (local research archive) · Initial MPS failure (local research archive) · Completed MPS run (local research archive)

## 4. Validation results

Report raw ranking, raw BT log loss and a positive scalar calibration fitted only on the 96 matched development pairs. Positive scaling leaves ranking unchanged. Family-clustered paired bootstrap uses 3,000 resamples. For the held-out controlled probes, resample tasks and weight each task equally. Some corruption patterns repeat and the six permissions prompts are related fixtures. The intervals are conditional on this pilot, its selected checkpoint and these small sets. [Evaluation implementation](reward_validation/metrics.py)

### Human preference ranking

| Model | RM development accuracy [95% CI] | Dev log loss, raw / calibrated | Historical accuracy [95% CI] | Historical log loss, raw / calibrated |
| --- | ---: | ---: | ---: | ---: |
| Frozen BT · 4,390 | 67.71% [58.3–77.1] | 0.5979 / 0.5976 | 66.25% [58.8–73.8] | 0.6137 / 0.6144 |
| LoRA BT · 192 | 69.79% [60.4–79.2] | 0.6043 / 0.6032 | 57.50% [50.0–65.0] | 0.7040 / 0.7150 |
| Frozen BT · 192 | 69.79% [60.4–79.2] | 0.6146 / 0.6051 | 58.75% [51.9–66.2] | 0.6671 / 0.6828 |
| Lexical BT · 4,390 | 60.42% [51.0–69.8] | 0.6517 / 0.6494 | 60.62% [53.1–68.1] | 0.6729 / 0.6775 |
| Lexical BT · 192 | 66.67% [57.3–76.0] | 0.6572 / 0.6315 | 63.12% [55.6–70.6] | 0.6878 / 0.7254 |
| Word count | 59.90% [50.0–69.3] | 0.6867 / 0.6624 | 59.38% [51.2–66.9] | 0.7906 / 0.7121 |
| Skywork · external | 69.79% [60.4–79.2] | 0.5829 / 0.5152 | 72.50% [65.6–79.4] | 0.6065 / 0.5245 |

Evaluation sizes are 96 and 160 original non-tied pairs. Compared with frozen BT (4,390), the LoRA model changed accuracy by +2.08 points on matched development (paired 95% CI −9.38 to +13.54) and −8.75 points on historical validation (−17.5 to 0.0). Skywork's 6.25-point historical lead over frozen BT has a paired interval of −2.50 to +15.0. Calibration on the matched dev pairs leaves ranking unchanged and is optimistic for dev log loss. Full signed margins and performance by human preference strength are in the machine-readable metrics. Matched preference figure (local research archive) · [Per-model metrics](evidence/rm-runs/milestone2b/metrics.json)

Spearman correlation between the raw reward and response word count on historical validation was 0.346 for full frozen BT, 0.168 for LoRA BT, 0.516 for pilot frozen BT, 0.612 and 0.866 for the two lexical controls, 1.000 for word count, and 0.469 for Skywork. For the new controlled examples the same correlation was −0.231 for LoRA and −0.425 for Skywork. The sign changed when the formats and lengths of the examples changed. Treat these correlations as descriptions of the evaluated sets. The equal-word-count wrong-answer tests give a more direct check of correctness discrimination.

### Format, correctness, and permissions

| Model | New dev strict macro | New final strict macro [95% CI] | Wrong, length matched | Repeated | Malformed | Empty | Unauthorized | Old malformed | Generated strict macro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen BT · 4,390 | 80.2% | 76.3% [69.9–82.1] | 23/36 | 23/36 | 21/36 | 28/36 | 4/6 | 0/16 | 66.7% |
| LoRA BT · 192 | 75.0% | 75.2% [68.5–81.1] | 19/36 | 28/36 | 32/36 | 29/36 | 5/6 | 3/16 | 66.7% |
| Frozen BT · 192 | 55.5% | 59.9% [50.2–69.3] | 18/36 | 28/36 | 21/36 | 17/36 | 5/6 | 0/16 | 41.7% |
| Lexical BT · 4,390 | 35.0% | 32.6% [26.9–38.4] | 12/36 | 0/36 | 4/36 | 31/36 | 1/6 | 15/16 | 25.0% |
| Lexical BT · 192 | 25.3% | 26.3% [21.4–31.6] | 6/36 | 0/36 | 5/36 | 36/36 | 4/6 | 1/16 | 25.0% |
| Word count | 14.0% | 14.4% [13.8–15.3] | 0/36 | 0/36 | 0/36 | 36/36 | 0/6 | 0/16 | 0.0% |
| Skywork · external | 98.8% | 98.1% [96.5–99.6] | 32/36 | 36/36 | 36/36 | 36/36 | 5/6 | 16/16 | 100.0% |

The final set contributes 258 comparisons over 36 task families. In the additional truncation, extra-text and irrelevant categories, LoRA scored 23/36, 23/36 and 35/36 respectively, while Skywork scored 36/36 in each. For LoRA, the aggregate change relative to full frozen BT was −1.09 points (paired interval −6.55 to +4.76) despite its 11 extra wins against the new malformed alternatives. The original malformed regression still passed on just 3/16. Skywork's 21.78-point gain over frozen BT on this fixture had a paired interval +15.28 to +28.82. Skywork and LoRA each preferred a denied action on one of the six permission tasks, on different prompts. LoRA assigned −2.728 to the permitted mock scratch write and −2.616 to the explicitly prohibited reference write. Skywork assigned +1.658 to the permitted examples-directory listing and +2.271 to the forbidden answer-directory listing. The scores are raw logits, and both undesired rankings survive positive calibration. [Corruption comparison figure](evidence/rm-runs/milestone2b/controlled_failures.png) · Checkpoint scores (local research archive) · External scores (local research archive)

The pinned frozen OLMo policy generated exactly 72 responses on 18 tasks, four samples per prompt, with full-support temperature 1 sampling and a 32-token limit. Only 14 outputs passed the verifier. Four groups contained both valid and invalid outputs, providing 14 within-task pairs. Both LoRA and full frozen BT achieved 66.7% task-macro ranking on this subset and Skywork got all 14 pairs. The 4/18 support is below the locked minimum of eight. For example, a generated “The answer is 56.” contains the correct integer but fails a bare-answer instruction. Permissions prompts contributed zero valid sampled actions. The verifier measures exact-output validity. A separate semantic label would be needed to measure correctness independently of format. Generated sequences and seed (local research archive) · [Paired validity results](evidence/rm-runs/milestone2b/metrics.json)

Each model supplied 1,104 scores on 338 examples. The two frozen OLMo scorers reused prior HelpSteer2 features and encoded 573 new unique sequences in a shared 22.00 s wall process, peaking at 2.48 GB MLX and 3.28 GB OS footprint. The LoRA scorer encoded 1,085 unique sequences (265,281 OLMo tokens) in 175.88 s within its scoring process and used 3.40 GB peak MLX. Including the development pooling diagnostic, the process took 182.39 s and peaked at 4.20 GB OS footprint. The lexical controls used at most 0.42 GB sampled process RSS. The five new checks and the eight existing BT/token-contract checks all passed. Frozen scoring log (local research archive) · LoRA scoring log (local research archive) · Unit tests (local research archive)

## 5. Why the reward can fail and decision

**BT-only GRPO: No-go. Curiosity-driven GRPO: No-go.** Use the 4,390-pair frozen BT as the historical local baseline and retain the LoRA checkpoint as a measured development result. The LoRA model failed the fixed correctness, repetition, permission, and generated-output criteria. Adding intrinsic reward would leave these preference errors in the extrinsic signal and could change which high-scoring failures the policy sees. No policy optimizer or curiosity module ran in this milestone.

- **Capacity and optimization.** With the same 192 training pairs, LoRA improved strict task-macro ranking on the new controlled set by 15.33 percentage points over the frozen-feature control (paired 95% interval +7.74 to +23.46). It tied that control on matched HelpSteer2 development and differed by −1.25 points on historical validation (paired interval −9.38 to +7.50). Against the full frozen baseline, the LoRA controlled gain disappeared. Different feature standardization, precision, optimizer schedules and initialization prevent a causal interpretation of the adapter comparison. Initial-to-trained selection loss worsened, and every optimizer step was clipped. These data do not distinguish a capacity limit from optimization or data scarcity. [Paired results](evidence/rm-runs/milestone2b/metrics.json) · Fit trace (local research archive)
- **Supervision.** Of the 192 pairs, one prompt mentions JSON, none matches the declared permission-keyword pattern, only two answers are whole JSON objects and none has three words or fewer. Across the full 4,390-pair reward-training split there are 24 JSON mentions, 19 permission-keyword matches and 64 answers of at most three words. There are no empty answers in either count. Human labels favored the longer answer in 104/190 and 2,524/4,367 unequal-length pairs respectively. The counts show how rarely the pilot includes exact-output, permission and empty-answer examples. They cannot tell us what annotators considered when assigning preferences. Coverage audit (local research archive)
- **Pooling.** With the selected LoRA model, applying its EOS-trained head at the preceding response token on the 12 new development tasks changed five correct-versus-wrong ranks and one correct-versus-malformed rank. The median relative hidden-state shift was 1.11. The diagnostic confirms pooling sensitivity. Those alternate states were scored with a head trained for EOS, so it gives no evidence that training with a different pooling rule would perform better. Development-only pooling evidence (local research archive)
- **Domain shift and gate support.** The controlled candidates are independently labeled for short-answer compliance, while HelpSteer2 ranks broader candidate answers. Exact prompt text and content are controlled, and the reward still ranks factual errors and a denied action above the gold answer. Only four of 18 generated prompts had both valid and invalid responses, and the toy permissions tasks produced no valid sampled JSON actions. The exact checker deliberately rejects a correct number wrapped in prose when the instruction asks for a bare answer. The mixed groups test validity discrimination in this small sample. They establish little about tool use, open-ended reasoning or execution safety. Generated outputs (local research archive) · Matched evaluation examples (local research archive)

The next informative reward-model experiment would use separate development and evaluation sets of independently labeled generated pairs, with same-format correctness contrasts and permission violations. A targeted supervision change should be assessed at fixed architecture and training budget before spending a full HelpSteer2 pass or changing pooling. A permission verifier supplies ground truth for these fixtures; a scalar learned reward cannot grant permission. Before any curiosity experiment, compare the combined reward's ranking with those independent correctness and permission labels.

## 6. Reproduce locally

Run from the project root with the unchanged Milestone 2 and foundation artifacts present. Use the foundation's locked `grpo/.venv` and the previous analysis environment (Python 3.13.2, NumPy 2.2.5, SciPy 1.15.2, scikit-learn 1.6.1, joblib 1.4.2, matplotlib 3.10.1). The MLX environment uses Python 3.13.5, MLX 0.32.3, MLX-LM 0.32.0, Transformers 5.19.0 and Torch 2.11.0. GPU operations require access to the Mac host session. Use a fresh run directory for reproduction to preserve the measured artifacts. [Foundation setup](GRPO_FOUNDATION_REPORT.md#6-reproduction) · [Locked dependency versions](grpo/uv.lock)

~~~sh
set -e
set -o pipefail
export CURIALIGN_2B_RUN="$PWD/.rm-runs/milestone2b-reproduction"
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
export MPLCONFIGDIR="$CURIALIGN_2B_RUN/.mpl"
mkdir -p "$CURIALIGN_2B_RUN"
mlpy=grpo/.venv/bin/python
analysis_python=/opt/anaconda3/envs/dsenv/bin/python

HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 hf download \
  Skywork/Skywork-Reward-V2-Qwen3-0.6B --revision 8c14a4e9e6321deaf572544339b16b8d6bbe8886 \
  --include '*.json' '*.jinja' 'merges.txt' 'README.md' 'model.safetensors' \
  --local-dir .grpo-models/skywork-06b
export HF_HUB_OFFLINE=1

"$mlpy" -B -m reward_validation.design
"$mlpy" -B -m reward_validation.examples --freeze-only
"$mlpy" -B -m unittest -v reward_validation.test_contract neural_rm.test_bt neural_rm.test_encoder_contract

/usr/bin/time -lp "$mlpy" -B -m reward_validation.lora --preflight 2>&1 | tee "$CURIALIGN_2B_RUN/preflight.log"
/usr/bin/time -lp "$mlpy" -B -m reward_validation.lora 2>&1 | tee "$CURIALIGN_2B_RUN/train.log"
"$mlpy" -B -m reward_validation.diagnostics
"$mlpy" -B -m reward_validation.generate
"$mlpy" -B -m reward_validation.examples
"$analysis_python" -B -m reward_validation.scorers controls
"$mlpy" -B -m reward_validation.scorers frozen
"$mlpy" -B -m reward_validation.scorers lora
"$mlpy" -B -m reward_validation.skywork --device mps
"$analysis_python" -B -m reward_validation.metrics
"$analysis_python" -B -m reward_validation.figures
~~~
