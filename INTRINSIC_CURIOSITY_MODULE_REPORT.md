# Offline intrinsic curiosity on frozen OLMo

**The predictor learned familiar transitions, but its reward is unsuitable as an unqualified exploration bonus.** Length-matched malformed edits scored above their original OLMo completion on **20/20** eligible prompts, and repetitive edits scored higher on **16/20**. We measured these scores with a frozen policy. Whether training on the reward changes useful exploration remains untested. Recorded scores (local research archive) · [Diagnostic figure](evidence/rm-runs/bounded-study/intrinsic_curiosity.png)

## 1. Implementation and reference

The supplied PDF identifies itself as arXiv:2501.11463v2, dated 31 May 2025. The primary references are that CD-RLHF paper, its official repository at `467189a5b437cf31208372821cf8fcb8cf77c095`, and CuriAlign's prior implementation crosswalk. The paper uses squared L2 for the forward-prediction objective. The pinned release trains the predictor on unsquared L2, jointly learns the source and target encoder, and computes whitening moments after zeroing padding but over the entire tensor before its top-k gate. CuriAlign uses the previously specified fixed target, squared loss, masked pre-gate calibration from separate rollouts, and completion-level aggregation. The released PPO reward placement, critic, and KL handling are outside this offline implementation. [Paper §3 and Appendix D](https://arxiv.org/html/2501.11463v2) · [Pinned ICM layers](https://github.com/ernie-research/CD-RLHF/blob/467189a5b437cf31208372821cf8fcb8cf77c095/applications/DeepSpeed-Chat/dschat/rlhf/rlhf_engine.py#L25-L63) · [Pinned loss and reward](https://github.com/ernie-research/CD-RLHF/blob/467189a5b437cf31208372821cf8fcb8cf77c095/applications/DeepSpeed-Chat/dschat/rlhf/ppo_trainer.py#L375-L390) · [Preimplementation decisions](CURIALIGN_PREIMPLEMENTATION_REVIEW.md#13-which-formulation-to-use)

For prompt length $P$, generated action $a_t$ at zero-based sequence position $P+t$ (with $t=0$ for the first action), the predictor uses $h_{P+t-1}$ and the frozen token embedding $E(a_t)$ to predict the projected state $h_{P+t}$. The states are the final normalized causal hidden states of the bare pinned OLMo2 SFT model. OLMo weights are INT8 with FP32 model arithmetic, matching the foundation parity path. Two fixed seeded QR projections map 2,048 hidden dimensions to 64 and frozen input embeddings to 32. A 96→128→128→64 MLP has 37,184 trainable parameters. No learned projection changes the targets. [Extractor and alignment](bounded_study/extract.py) · [Tested ICM math](bounded_study/icm_math.py) · [CPU predictor](bounded_study/icm.py)

$$
z_t=P_s^\top h_{P+t-1},
\qquad x_t=\big[z_t;P_a^\top E(a_t)\big],
\qquad d_t=\|f_\omega(x_t)-P_s^\top h_{P+t}\|_2,
\qquad L=\frac{\sum_t m_t d_t^2}{2\sum_t m_t}.
$$

Validity $m_t$ selects recorded actual generated tokens before EOS, excluding EOS, padding and registered special IDs. Prompt and deterministic chat wrapper positions never enter the transition array. The final prompt state supplies causal context for the first allowed action. Its own token is never scored. A sampled EOS would remain in a future policy token mask. Zero valid tokens give zero completion reward and skip predictor loss.

The raw curiosity statistic $d_t/2$ is detached. Estimate its mean $\mu$ and population variance $v$ on valid tokens in the disjoint calibration prompts before gating. Then use the top-1 set of the exact stored behavior distribution $\pi_{\rm old}$:

$$
g_t=\mathbf 1[a_t\notin\operatorname{Top1}(\pi_{\rm old}(\cdot\mid x,a_{<t}))],
\quad c_t=m_tg_t\operatorname{clip}\left(\frac{\operatorname{stopgrad}(d_t/2)-\mu}{\sqrt{v+10^{-8}}},-3,3\right),
\quad C=\frac{\sum_t c_t}{\max(1,\sum_t m_t)}.
$$

The denominator includes valid tokens with zero gated reward. Holding raw errors fixed, repeating the same per-token pattern leaves its mean unchanged. Signed negative values are retained. Only predictor parameters receive gradients. A future actor would consume a detached fixed completion score; the framework's reference KL would stay separate. A fresh scorer snapshot must stay fixed for the full rollout batch. [Implementation](bounded_study/icm_math.py) · [Foundation GRPO math](GRPO_FOUNDATION_REPORT.md#2-training-flow)

## 2. Actual training and checks

Exactly four samples per prompt were drawn at temperature 1, without truncation of the sampling distribution, at a 28-token generation cap. The 20 training prompt families and 8 calibration prompt families use short prose tasks. The 48 new held-out prompt families cover the targeted validation domains. The ICM used no preference labels, verifier labels or reward-model scores for training or calibration. The final held-out domain and style differ from the training prose. Cache provenance identifies the frozen model digest, exact sampled IDs, behavior log probabilities, projections, masks and prompt groups. [Protocol](bounded_study/PROTOCOL.md) · Trajectory index (local research archive) · Exact-token features (local research archive)

| Natural split | Completions | Valid tokens | Half squared loss, initial → trained | Mean completion raw L2, initial → trained | Top-1 gate rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Familiar | 80 | 1,944 | 160.49 → 82.54 | 17.78 → 12.69 | 46.2% |
| Held-out prose used for moments | 32 | 778 | 164.67 → 122.25 | 18.10 → 15.59 | 50.3% |
| Held-out short-answer tasks | 192 | 1,210 | 174.75 → 176.79 | 18.29 → 17.75 | 23.4% |

The aggregate squared loss weights tokens, while mean completion L2 weights completions. The two measures can move in different directions. The final predictor was trained for 25 epochs, using CPU Adam at 0.001 and 128 valid transitions per batch. Fixed target variance was 5.180 and trained prediction variance 1.772. There was no live encoder in that process. The feature-cache digest and direct frozen reference/action probe outputs stayed unchanged. The saved predictor reloaded with bit-identical distances. Calibration gave $\mu=7.71875$ and $v=1.54586$. Teacher-forced versus sampled log-probability max error was $5.01\times10^{-5}$, with zero top-1 disagreements on all 3,932 valid natural tokens. Appending two padding tokens changed the tested valid projections by zero, and both pad actions remained masked. Mathematical tests verify the indexing, masking, forward loss and gradient isolation, empty behavior, signed calibration, multi-token gate and normalization denominator. Unit-test log (local research archive) · [Training metrics and epochs](evidence/rm-runs/bounded-study/icm_training.json) · Predictor checkpoint (local research archive)

As a descriptive separation check, rank familiar versus held-out completions by mean raw L2. The AUROC was 0.989 for held-out prose and 1.000 for the held-out short-answer tasks. An untrained predictor reached 0.600 and 0.614. The signed gated score gave 0.947 and 0.997, mean surprisal 0.577 and 0.348, and token-frequency novelty 0.891 and 0.992. A higher AUROC means the score more consistently ranks held-out completions above familiar ones. Familiar examples were optimized directly. Held-out domain and much shorter output lengths confound that comparison. The prose comparison is closer in style but its samples also set the whitening moments. The scores distinguish familiar completions from held-out completions in this corpus. The comparison does not measure information gain or useful exploration. Held-out calculations (local research archive)

## 3. Artifact sensitivity and cost

A group contributed counterfactual edits only if it contained a sampled completion with at least five eligible tokens. Twenty of 48 groups qualified. Each edit had the original's exact valid-token count. The repetitive edit repeats the first two observed content tokens. The irrelevant edit substitutes unrelated text. The malformed edit uses a fixed invalid-looking prefix with initial sampled tokens. We teacher-force each edit through the same frozen policy to score it as a counterfactual. Only the original completions came from sampling. Compare three paired diagnostics, each averaged over all valid tokens. Frequency novelty is negative log of additive-one-smoothed unigram frequency on the 1,944 training tokens. [Edit construction](bounded_study/extract.py) · Token-level data (local research archive)

| Same-length edit | Curiosity change [paired 95% interval] | Edited version higher | Mean surprisal change | Frequency novelty change |
| --- | ---: | ---: | ---: | ---: |
| Repetitive | +0.138 [+0.015, +0.244] | 16/20 | +0.841 | +0.210 |
| Irrelevant | −0.075 [−0.187, +0.050] | 6/20 | +2.795 | −0.325 |
| Malformed | +0.742 [+0.616, +0.890] | 20/20 | +5.113 | +0.571 |

Intervals resample the paired prompts and condition on the fixed edit templates. In held-out sampled answers, Spearman correlation of curiosity with surprisal, unigram novelty and valid length was 0.622, −0.097 and −0.133. The gate matters. The irrelevant control sharply raised surprisal while its mean raw prediction error fell by 2.40. The repeated and malformed controls show that both prediction-error gating and surprisal can accentuate failure modes. These fixtures provide outcome contrasts, with no independent measurement of exploration benefit. [Complete per-control effects](evidence/rm-runs/bounded-study/icm_training.json)

Frozen generation and extraction took **84.71 s process wall**, peaking at **2.05 GB MLX** and **2.83 GB OS footprint** on the 18 GB M3 Pro. The cache occupies about 4.23 MB. CPU predictor fitting, reload and evaluation took 1.82 s inside the process and 3.30 s process wall, with 0.32 GB process peak RSS. Resource requirements at long context or with a concurrently resident trainable actor were outside this measurement. Metal timing (local research archive) · CPU timing (local research archive)

### Offline BT plus curiosity ranking

The shared scored inputs are the 48 new four-completion groups, using actual frozen OLMo samples. For each reward model, multiply its raw BT margin by the positive logistic slope fitted on the 24 targeted development tasks, then add $\eta C$ at the predeclared $\eta=0.1,0.25$. A shared additive offset would cancel within a prompt. The fitted slopes for mixed LoRA and Skywork reached the allowed upper bound of 20. Their small observed combination effects partly reflect that scale choice. We combined scores on a fixed batch. GRPO updates and reference KL were outside this calculation. [Ranking code](bounded_study/evaluate.py) · [Calibrations and combined metrics](evidence/rm-runs/bounded-study/evaluation.json)

| BT component | Changed top answer, $\eta=0.1$ / $0.25$ | Change in semantic strict wins at $0.25$ | Change in exact strict wins at $0.25$ |
| --- | ---: | ---: | ---: |
| HelpSteer2-only LoRA | 1/48, 7/48 | −11.5 pp | −5.9 pp |
| Mixed LoRA | 0/48, 1/48 | 0 pp | 0 pp |
| Full frozen BT | 1/48, 4/48 | −3.8 pp | −2.0 pp |
| Skywork | 0/48, 0/48 | 0 pp | 0 pp |

With HelpSteer2-only BT at 0.25, one group's top answer changed from valid to invalid and one changed in the reverse direction for both validity labels. At 0.1, the same model lost 3.8 points of semantic discrimination and 2.9 points of exact discrimination. Other tested arms made no validity-worsening top flip in this sample. The analysis gives no evidence of useful exploration, and minimal rank changes in strong-margin groups do not rule out harmful tie breaking. The equal-length malformed perturbation remains a direct counterexample for the intrinsic reward.

**Recommendation.** Keep curiosity offline. Continue to qualify BT using independent semantic and permission outcomes. Before any combined GRPO run, establish useful exploration on independently judged agent trajectories, verify rewards on repetitive and malformed actions, and recheck ranking changes under a calibration with justified dose and scale. Any later GRPO loss should consume a fixed detached completion reward and apply reference KL separately once. [Track A report](TARGETED_REWARD_VALIDATION_REPORT.md) · [Preimplementation GRPO architecture](CURIALIGN_PREIMPLEMENTATION_REVIEW.md#3-grpo-integration)

## 4. Reproduce the offline component

From the workspace root with the verified foundation artifacts and locked environments. The extraction and fitting commands create the run artifacts once.

~~~sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
mlpy=grpo/.venv/bin/python
analysis=/opt/anaconda3/envs/dsenv/bin/python
"$mlpy" -B -m bounded_study.fixtures
"$mlpy" -B -m unittest -v bounded_study.test_components
/usr/bin/time -lp "$mlpy" -B -m bounded_study.extract
/usr/bin/time -lp "$mlpy" -B -m bounded_study.icm
"$mlpy" -B -m bounded_study.heldout
"$analysis" -B -m bounded_study.figures icm
~~~
