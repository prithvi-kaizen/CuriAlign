# CuriAlign GRPO foundation

29 November 2026 · Local Apple Silicon · Bounded engineering validation

## Scope and status

This milestone builds a response-level, on-policy LoRA training pipeline. It uses a deterministic integer-answer verifier so a reward can be checked without a learned model. Training on the HelpSteer2 data, Bradley–Terry fitting, curiosity, software agents, full-scale policy training and research ablations are outside this milestone.

**Validated on the pinned OLMo SFT model.** The checkpoint and tokenizer passed provenance and unquantized conversion checks. INT4 failed the parity gate on one probe. INT8 passed and completed **three genuine on-policy GRPO adapter updates** with the frozen backbone and reference verified unchanged. The trained adapter reloaded with identical logits and generated token IDs. The smoke run verifies that the training and reload steps work. It does not measure capability gains.

## 1. Source control, reference and environment

| Item | Verified configuration |
| --- | --- |
| Local Git | Baseline commit **7f2735b** preserves the existing source and reports. The research datasets, weight files, old experiment outputs, and PDFs stay in their existing locations. No remote is configured and nothing was pushed. |
| CD-RLHF | Exact detached SHA **467189a5b437cf31208372821cf8fcb8cf77c095**. Original files and Git metadata are read-only and the checkout is clean. Local reference (local research archive) · [Primary source](https://github.com/ernie-research/CD-RLHF/tree/467189a5b437cf31208372821cf8fcb8cf77c095) |
| mlxrl | Exact detached SHA **d2d9ea89a7168b9737a574ee2cc510af29a0acab**, reporting version 0.4.1. It is built unmodified from a clean local reference path. [Pinned source](https://github.com/inductiveML/mlxrl/tree/d2d9ea89a7168b9737a574ee2cc510af29a0acab) |
| SFT actor | AllenAI OLMo-2-0425-1B-SFT, revision **0d85a3d037876ce6ac7d4311d994400fc66ac27f**. The expected published weight file is 2,969,891,414 bytes with SHA-256 **338aeb8b3049cc9b19ba1f3e6df4b5280f3e002b5ae9e38328a353d8f072d534**. [Pinned model card and files](https://huggingface.co/allenai/OLMo-2-0425-1B-SFT/tree/0d85a3d037876ce6ac7d4311d994400fc66ac27f) |
| Runtime | Isolated macOS arm64 Python **3.13.5**, uv lock, MLX and MLX Metal **0.32.3**, MLX-LM **0.32.0**, PyTorch **2.11.0**, Transformers **5.19.0**, Safetensors **0.8.0**, NumPy **2.5.5**. No changes to the previous reward environment. The lock checksum is **98a5c058417a2c2560954b361851479550e148202798004f01b637e12fcf2d83**. [Dependency inputs](grpo/pyproject.toml) · [Lock](grpo/uv.lock) |
| Machine | Apple M3 Pro, 18 GiB unified memory, 11 CPU cores, 14 GPU cores, macOS 27.2. MLX initialized as **Device(gpu, 0)**. PyTorch reported MPS available. Free data volume was about 60 GiB at the hardware check. |

## 2. Training flow

1. **Verify the starting model.** Check the original file's SHA-256 before opening it. Load the tensor archive with PyTorch's weights-only mode, write safetensors, and compare Hugging Face and MLX on the same three chat prompts. Require exact token IDs, matching special tokens, and agreement on greedy next tokens at the unquantized FP32 parity gate. Convert a separate copy to MLX affine INT4. Require forward KL from HF at or below 0.25 nats on every probe. If INT4 fails that specific gate, measure INT8 at the same bound. Quantization can alter logits even when greedy tokens match. [Checkpoint preparation and parity](grpo/model_setup.py) · [Launcher](grpo/run_foundation.sh)
2. **Sample four answers to the same prompt.** The frozen quantized base and current LoRA adapters form the actor. The smoke configuration samples from the full softmax at temperature 1, no top-k, top-p, or min-p truncation, with a cap of 12 generated tokens. An encountered EOS remains a valid generated action. Each member is sampled independently from the same policy before any update. The initial actor and the adapter-disabled reference agree before learning. [Rollout and seed setup](grpo/smoke.py)
3. **Score each whole answer.** Correct integer receives 1. A wrong standalone integer receives 0.25 for obeying format. Other output receives zero. A group with equal rewards gives no reward-learning signal. Record the entire group and skip it for this bounded smoke run. The configuration allows 16 groups to obtain three nondegenerate updates. The reward function is a callable, independent of policy and reference probabilities. [Verifier](grpo/rewards.py) · [Training loop](grpo/smoke.py)
4. **Freeze one training batch.** Preserve the sampler's selected-token log-probabilities and compare them with the raw cached-forward and independently recomputed trainer log-probabilities. Use the recorded actual behavior probabilities as the importance-ratio denominator. Check right-padding and prompt exclusion. Read the frozen reference probabilities with adapters temporarily disabled. That shares the same packed base and needs no second resident language model. [Upstream rollout](https://github.com/inductiveML/mlxrl/blob/d2d9ea89a7168b9737a574ee2cc510af29a0acab/mlxrl/rollout/naive.py#L92-L143) · [Upstream reference and mask](https://github.com/inductiveML/mlxrl/blob/d2d9ea89a7168b9737a574ee2cc510af29a0acab/mlxrl/policy/logprobs.py#L90-L157) · [Probability verification](grpo/smoke.py)
5. **Update LoRA only.** Compare a zero-advantage, zero-KL control to the first real reward update with KL coefficient zero and Adam without weight decay. Record the gradient norm seen by the actual optimizer and the adapter change. Later smoke updates use separate KL with coefficient 0.02. The measured full-model layout was rank 4, scale 8, dropout zero on query and value projections in all 16 blocks, with batch microchunks of one completion. Snapshot all frozen parameter tensors and a reference logit/feature probe. Save the trained adapter, free the live actor, and reload into a fresh actor. Require matching arrays, logits and greedy probe output after reload. [Optimizer wiring](grpo/smoke.py) · [Upstream microbatch update](https://github.com/inductiveML/mlxrl/blob/d2d9ea89a7168b9737a574ee2cc510af29a0acab/mlxrl/train/grpo.py#L303-L428)

### Mathematics in plain words

Each answer gets one reward. Subtract the mean reward of the four answers and divide by their standard deviation to obtain the answer’s advantage. Every generated token of that answer gets the same advantage. GRPO raises the probability of tokens associated with better answers and lowers it for worse ones. It compares the current policy with the policy that actually sampled the tokens. Clipping limits how far the optimizer can benefit from moving an already improved ratio. The separately frozen reference supplies a KL penalty to limit drift from the starting model.

For a group of $G=4$, use the upstream population variance and epsilon inside the square root. Let $m_{it}$ be the completion-token mask and $T_i=\sum_t m_{it}$.

$$
A_i=\frac{R_i-\overline R}{\sqrt{G^{-1}\sum_j(R_j-\overline R)^2+10^{-8}}},
\quad
\rho_{it}=\exp(\log\pi_\theta(a_{it}\mid h_{it})-\log\pi_{\mathrm{old}}(a_{it}\mid h_{it})),
\quad
u_{it}=\frac{\pi_\mathrm{ref}(a_{it}\mid h_{it})}{\pi_\theta(a_{it}\mid h_{it})}.
$$

$$
L=\frac{1}{G}\sum_{i=1}^G \frac{1}{T_i}\sum_t m_{it}
\left[-\min\bigl(\rho_{it}A_i,\operatorname{clip}(\rho_{it},0.8,1.2)A_i\bigr)
+\beta\bigl(u_{it}-\log u_{it}-1\bigr)\right].
$$

The optimizer minimizes $L$. $R_i$, $A_i$, reference log-probabilities and rollout log-probabilities are fixed during policy differentiation. This is the original-style equal-completion reduction, with symmetric clipping and the standard nonnegative sampled KL term. Reference KL stays outside the verifier. The KL expression is the per-token estimator used by the loss. It is not an exact vocabulary-wide KL measurement when evaluated on old-policy samples. Zero-advantage control and the initial $\beta=0$ update establish whether the observed gradient came from reward. [Objective](grpo/objective.py) · [Upstream group normalization and KL](https://github.com/inductiveML/mlxrl/blob/d2d9ea89a7168b9737a574ee2cc510af29a0acab/mlxrl/algo/grpo.py#L389-L434) · [DeepSeekMath §§4.1.1–4.1.2](https://arxiv.org/abs/2402.03300)

**Hand calculation.** For rewards $(1,0,1,0)$, the mean is 0.5 and variance is 0.25, giving advantages essentially $(+1,-1,+1,-1)$. A tied group gives four zeros. For a two-completion clipping test with advantages $+1,-1$ and valid ratios $(1.5,0.5)$ and $(0.5)$ respectively, the first surrogate is $(1.2,0.5)$ and the second is $-0.8$. Equal completion weighting gives policy loss $-0.025$. With reference-to-policy probability ratios $(0.5,1)$ and $(2)$, the masked KL is $0.201713$. At $\beta=0.1$ the total loss is about $-0.004829$. A padding slot with unrelated probabilities has no effect. The numerical test also checks signs of the gradient at ratio one. [Tests](grpo/test_foundation.py)

### Sampling and frozen reference details

mlxrl's generic rollout records raw model log-probabilities. Those differ from behavior probabilities if sampling uses temperature scaling or truncation. The smoke implementation uses the same FP32 logit boundary for generation and training and a full-support sampler. Logging records the selected token under the actual normalized sampler law. Cached and teacher-forced paths can differ by floating-point rounding. The gate allows at most 0.03 nats absolute max difference for the full-model test, with a tighter $2\times10^{-5}$ tolerance between the raw sampling path and sampler normalization. The sampler's actual value still supplies the denominator after verification. The top-one sampler recording option only records a diagnostic. It supplies no bonus, filtering, or token-level advantage. [Sampler law](https://github.com/inductiveML/mlxrl/blob/d2d9ea89a7168b9737a574ee2cc510af29a0acab/mlxrl/sampling.py#L44-L93) · [Smoke tests and captured probabilities](grpo/smoke.py)

To score the reference, the wrapper disables the LoRA scales, runs the frozen base model and materializes the arrays before restoring the scales. The wrapper exposes final normalized reference hidden states with gradients stopped. A future scorer can consume those states and the rollout token IDs. This milestone never fits a predictor, estimates or rewards curiosity, or uses that representation as a training signal. [Adapter-disabled context](https://github.com/inductiveML/mlxrl/blob/d2d9ea89a7168b9737a574ee2cc510af29a0acab/mlxrl/policy/logprobs.py#L54-L66) · [Reference feature path](grpo/smoke.py)

## 3. Deviations and carry-forward decisions

| Reference behavior | Foundation decision and rationale |
| --- | --- |
| CD-RLHF uses DeepSpeed/CUDA PPO and a trained critic with GAE. Its appendix writes a policy/reference PPO ratio and the release uses policy/rollout. | Use mlxrl on Metal and critic-free, completion-level GRPO. Use policy/rollout for the clipped ratio and a separate policy/reference KL. No CUDA infrastructure or value loss is carried over. |
| CD-RLHF combines dense sampled reference log-ratio, terminal learned RM score, and per-token intrinsic bonus. | Use a scalar, deterministic completion verifier and a separate KL loss. No learned reward, intrinsic term, RM clipping, ICM loss, whitening, or top-k bonus is active. |
| Released PPO slice can put terminal reward on a padded action. | Keep rewards as completion scalars. Build a length-based mask independently of token value, retaining actual EOS while removing right-padding and prompt tokens. |
| CD-RLHF generally samples with shaped generation settings and trains on its own task-specific SFTs. | Use full-support temperature-one sampling, explicit template/token checks, a different published SFT intermediate and a short math verifier. This design tests whether policy updates are wired correctly. It cannot reproduce the paper's diversity comparisons. |
| Pinned mlxrl **GRPOAlgorithm** is unclipped by default. Its DAPO path uses asymmetric clipping and token reduction by default. | The only policy loss extension adds symmetric 0.2 clipping and selects completion-mean reduction. Reuse mlxrl's normalized advantages, KL, clipping helpers, masking, batching, frozen-reference context and optimizer. The pinned code is unchanged. No DAPO or Dr. GRPO algorithm was substituted. |
| CD-RLHF trains a wide forward model and encoder, and its paper and code differ on loss norm, whitening, gradient flow and masking. | Preserve its source as the primary ICM reference and use the existing preimplementation crosswalk. The smoke code deliberately leaves ICM integration for a later milestone. No choice about the later curiosity objective is tested here. |

[Preimplementation review and paper/code comparison](CURIALIGN_PREIMPLEMENTATION_REVIEW.md) · [CD-RLHF trainer lines 242–316](https://github.com/ernie-research/CD-RLHF/blob/467189a5b437cf31208372821cf8fcb8cf77c095/applications/DeepSpeed-Chat/dschat/rlhf/ppo_trainer.py#L242-L316) · [Original audit](CURIALIGN_IMPLEMENTATION_AUDIT.md)

## 4. Unit and fixture tests

**Pinned tokenizer.** Hugging Face and MLX-LM produced exactly the same chat token IDs and decoded text on three probes of lengths 25, 16 and 20. Both expose EOS ID 100257 and padding ID 100277. This check reads the pinned tokenizer files and does not require model weights. Evidence (local research archive)

**Eight foundation tests passed** in the installed locked environment on the Mac GPU. Six cover the verifier, exact group normalization and ties, masks with an EOS/pad ID collision, the full-support sampler, hand-calculated clipping and KL, and gradient separation. Two run true reward-driven gradient updates in tiny random OLMo2 instances. These are engineering fixtures with a 64-token vocabulary, two blocks and width 32, not evaluations or measurements of the published 1.485B-parameter SFT checkpoint. The fixture reward is the mean scaled generated token ID. It makes the four observed rewards independently verifiable. The fixture update used rank 2, Adam without weight decay, learning rate 0.001, and $\beta=0$.

| Measured fixture outcome | FP32 base | 4-bit affine base |
| --- | ---: | ---: |
| Group rewards | 0.4140, 0.6045, 0.6508, 0.6653 | 0.6175, 0.6720, 0.4325, 0.4947 |
| Zero-advantage gradient norm and adapter change | 0 and 0 | 0 and 0 |
| Reward-driven adapter gradient norm | 1.307128 | 0.761862 |
| Maximum adapter weight change | 0.003162276 | 0.003162272 |
| Sampler vs independently recomputed policy log-probability, maximum absolute difference | $9.54\times10^{-7}$ | $1.43\times10^{-6}$ |
| Cached vs independently computed reference log-probability, maximum absolute difference | 0 | $9.54\times10^{-7}$ |
| Frozen base SHA and reference features across update | Exact | Exact |
| Adapter reload into a new fixture and probe logits | Exact | Exact |
| Generated tokens and rollout time | 38 in 0.0489 s, ~777 tokens/s | 46 in 0.2177 s, ~211 tokens/s |
| Bounded optimizer update time | 0.00939 s | 0.00759 s |

The eight-test process had elapsed wall time **4.40 s** including imports, maximum RSS **369,557,504 bytes**, and zero recorded swaps. With so few tokens, compilation and catch-up affect the measured throughput. The fixture cannot predict throughput, memory use or convergence for the 1.485B model. Full test transcript (local research archive)

**Conversion preflight on a separate random fixture.** A width-64 OLMo2 with the original tokenizer passed the HF-to-MLX conversion gate. Unquantized FP32 maximum logit error was 0.000207 with matched greedy next tokens on all three probes. Group-64 affine 4-bit conversion gave maximum HF-to-MLX KL 0.001107 nats on this fixture and changed greedy next tokens. These tests exercise the real loaders and quantization command using synthetic weights. FP32 fixture parity (local research archive) · 4-bit fixture parity (local research archive)


## 5. Measured results on the pinned SFT checkpoint

### Conversion and inference parity

The original 2,969,891,414-byte tensor archive passed the pinned SHA-256 check. It contains **1,484,916,736 BF16 parameters**. Hugging Face loaded the converted safetensors without missing, unexpected, or mismatched parameters. The three exact template-tokenized probes agree across runtimes, including their next greedy token IDs **791, 6161, 52430**. The unquantized run used FP32 compute. The table reports the recheck for both quantized checkpoints at the same FP32 compute dtype used by the actor. Weight verification and HF outputs (local research archive) · Unquantized parity (local research archive)

| Candidate | Max absolute logit error vs HF | Forward KL over the three probes, nats | Decision |
| --- | ---: | --- | --- |
| Unquantized MLX, FP32 compute | 0.00005436 | $5.61\times 10^{-11}$, $6.33\times 10^{-11}$, $5.67\times 10^{-12}$ | Passed exact tokenizer, greedy selection and unquantized logit gate |
| Group-64 affine INT4, FP32 compute | 5.98246 | 0.769517, 0.043977, 0.019357 | Rejected by the predefined per-probe 0.25-nat gate, before training |
| Group-64 affine INT8, FP32 compute | 0.271834 | 0.000792, 0.000445, 0.000795 | Passed. Used for training from the same SFT revision |

The first quantized check was at the stored BF16 floating-parameter dtype. It measured maximum KL 0.792515 for INT4 and 0.002109 for INT8, with the same acceptance decisions. The final parity check uses the actor's FP32 compute dtype explicitly. The launcher switches precision only if the INT4 parity program returns its specific threshold-failure code and the INT8 check then passes. Other failures stop the run. The model checkpoint provenance, reward, GRPO loss and training method stay the same. INT4 failure (local research archive) · INT8 success (local research archive) · [Launcher](grpo/run_foundation.sh)

### Three on-policy adapter updates

The INT8 actor ran **seven groups of four**, for 28 generated completions and 156 tokens. Four groups had tied rewards and were recorded and skipped. The optimizer updated the weights on the three groups with mixed rewards. The trainable set was **524,288 LoRA parameters** in 32 modules, about **0.0353%** of the 1.485B base. For the first group, the deliberate zero-advantage control used the same online samples. With $\beta=0$ it produced **gradient norm 0 and adapter delta 0**. The first real update then used its nonzero reward advantages with $\beta=0$ and Adam without weight decay. Its **gradient norm was 6.263179** and max adapter delta was **0.000316227**. This isolates the actual reward signal from regularization. Groups (local research archive) · [Measured optimizer updates](evidence/grpo-runs/foundation-001/smoke/updates.jsonl)

| Update / group | Rewards | KL coefficient | Adapter gradient norm | Max adapter change in step | Sampled KL | Optimizer step seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 / 0 | 0.25, 0, 0.25, 0.25 | 0 | 6.263179 | 0.000316227 | about 0 | 0.286 |
| 2 / 1 | 0.25, 0, 0.25, 0.25 | 0.02 | 4.776669 | 0.000425534 | 0.040023 | 0.335 |
| 3 / 6 | 0, 0.25, 0.25, 0.25 | 0.02 | 6.505207 | 0.000496803 | 0.443014 | 0.326 |

For example, group 0 produced advantages approximately $(0.57735,-1.73205,0.57735,0.57735)$. The first update's sampled KL was $-9.58\times10^{-9}$ from FP32 subtraction near exact equality, and its KL coefficient was zero. All three steps logged mean old-policy ratios within $3\times10^{-6}$ of unity and no ratio clipping. Each step uses a fresh rollout and one optimizer update. The numerical unit test separately exercises active clipping on both signs.

The maximum difference between sampler-normalized and raw cached selected-token log-probabilities was **$9.39\times10^{-7}$ nats**. Maximum difference between the actual recorded behavior law and full teacher-forced actor likelihood was **$3.67\times10^{-5}$ nats** across the training groups. Cached and teacher-forced reference likelihoods agreed within **$1.62\times10^{-5}$ nats**. All completion masks matched actual lengths. Start-to-end maximum adapter difference was **0.00123855**. The frozen backbone's full parameter digest was identical before and after, **dc14d28d4a9ce5a8a0cd4775935f8f5e9a3fad0be5a924f34b19b5aece584b5f**. The frozen reference probe logits and final hidden states were elementwise identical. The trained-policy probe changed, with a largest logit difference of 7.4195. [Complete measured result](evidence/grpo-runs/foundation-001/smoke/results.json)

The **2,104,941-byte** adapter was saved, loaded into a fresh instance of the starting actor and checked against live output. Parameters and the complete probe logit vector matched exactly after reload. Greedy token IDs **1927, 100257** also matched. The adapter SHA-256 is **76977f7d5d6ce3b09b1b99ac6b4c0660e5bcf30a709074e881be8de7a29a6aa4**. The optimizer changed the adapter weights, and a fresh actor recovered the trained outputs from the checkpoint. All positive observed verifier scores were the integer-format partial reward. There were no exact answers in the required standalone format on these 28 training completions. Neither the measured policy change nor the reloaded text establishes improved arithmetic, preference alignment, or generalization. Trained adapter (local research archive)

### Local time and memory

| Actual measured phase or quantity | Value |
| --- | ---: |
| Original SHA verification, safe serialization, HF FP32 logits | 11.58 s process wall, 5.25 GB max RSS |
| Unquantized MLX comparison | 6.15 s process wall, 9.55 GB peak OS footprint |
| INT8 conversion | 5.12 s process wall, 3.97 GB peak OS footprint |
| INT8 rollouts | 156 generated tokens in 2.6065 s, **59.85 tokens/s** |
| Training loop | **5.114 s** including rollout, skipped groups, verification and updates |
| Scoring/parity/gradient portions of trained groups | 2.504 s including zero-advantage control and checks |
| Smoke validation | 7.764 s internal wall, **11.97 s** process wall including imports |
| Peak MLX live allocation through training | **2,225,921,244 bytes** (2.23 GB) |
| Smoke-process peak RSS and peak OS footprint | **2,490,138,624 bytes** RSS, **3,158,297,288 bytes** footprint |
| Adapter reload verification | 0.461 s within smoke process |
| Swaps reported during smoke process | 0 |

Each memory counter measures a different quantity. Read the values separately. The model checks and quantizations were separate processes. The verified original download took roughly an hour on this connection, with direct range retries after Xet 416 and connection errors. Download time is excluded from training measurements. The small group size, token cap, shared reference and microbatch of one define this resource envelope. Larger rollout groups, longer completions, independent reward models, and intrinsic modules need new measurements. HF process log (local research archive) · Unquantized MLX log (local research archive) · INT8 conversion log (local research archive) · Timed training transcript (local research archive)

## 6. Reproduction

Run from the project root. The following preserves the original CD-RLHF snapshots, keeps Python packages and downloaded weights local, and never pushes a remote branch. Run the clone commands only if the reference paths do not already exist.

~~~
mkdir -p references .grpo-models .grpo-runs
git clone --no-checkout --filter=blob:none https://github.com/ernie-research/CD-RLHF.git references/CD-RLHF
git -C references/CD-RLHF checkout --detach 467189a5b437cf31208372821cf8fcb8cf77c095
chmod -R a-w references/CD-RLHF

git clone --no-checkout --filter=blob:none https://github.com/inductiveML/mlxrl.git references/mlxrl
git -C references/mlxrl checkout --detach d2d9ea89a7168b9737a574ee2cc510af29a0acab
UV_CACHE_DIR="$PWD/.grpo-cache/uv" uv sync --project grpo --locked --python 3.13.5

hf download allenai/OLMo-2-0425-1B-SFT --revision 0d85a3d037876ce6ac7d4311d994400fc66ac27f \
  --local-dir .grpo-models/olmo2-sft --include '*.json' '*.bin' '*.md' 'LICENSE'

grpo/.venv/bin/python -B -m unittest -v grpo.test_foundation
grpo/run_foundation.sh .grpo-runs/foundation-reproduction
~~~

Give the final command a fresh output directory and the original weight archive. It checks the weight checksum and conversion before training, logs resources at each stage, and samples up to 16 groups to obtain three updates. It then saves the trained adapter and records the reload check. It halts on any assertion failure. The intermediate converted checkpoints live under the run directory. A subsequent smoke run can reuse the verified INT8 directory with a fresh output path.

~~~
grpo/.venv/bin/python -B -m grpo.smoke \
  .grpo-runs/foundation-001/olmo2-q8 .grpo-runs/smoke-reproduction
~~~

Both reference checkouts remained clean. No HelpSteer2 rows were used for GRPO, and no Bradley–Terry or curiosity training was performed.
