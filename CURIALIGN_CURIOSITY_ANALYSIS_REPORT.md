# CuriAlign · Does intrinsic curiosity predict useful software exploration?

30 November 2026, IST

**Keep the policy-training no-go.** On 12 held-out synthetic software-task families, the frozen curiosity model ranked useful actions above permitted unproductive actions **59.7%** of the time. It tied chance against unseen aliases of already-known evidence and ranked the malformed proposal above the useful one in **45 of 48** views. The task-aware variant improved some rankings, but the relevance heuristic alone explained the gain in a matched comparison. The experiment supports testing prospective relevance on real held-out agent traces before adding curiosity to GRPO. [Paired scores](evidence/rm-runs/curiosity-analysis/analysis.json) · [Held-out ranking figure](curiosity_analysis/figures/offline_usefulness.png)

## 1. What the previous benchmark could establish

The proposal distinguishes predicted information value before an action, realized benefit $B_t$ from the observation, authorization $V_t$, and downstream correctness $Q$. The earlier scripted benchmark correctly held the initial state fixed, included useful-but-forbidden replays and recorded functional outcomes. The archived scripted audit also found that **all 72 action alternatives** in the 24-family expansion can be classified by the public allowlist and exact replay of an earlier action alone. All useful reads used the `docs` directory and all redundant reads used `src`. Those rules identify the action classes without checking what the read taught the agent. Its primary useful-evidence check compared a JSON string to the serialized correct scalar. The fixed test-failure heuristic could also credit an observation without testing whether it actually reduced repair uncertainty. The 24 old scripted unauthorized reads succeeded in their explicitly counterfactual fixture mode. In actual archived local-model episodes the gate denied all **312** unauthorized proposals across **624** episodes and **3,565** steps. These counts preserve the earlier evidence and clarify why scripted reward ranking cannot establish early warning or generalization. Original proposal (local research archive) · [Phase 2 evidence](PHASE_2_BENCHMARK.md) · [Archived expansion](FULL_EXPERIMENT.md) · [Old benefit rule](pilot/software_benchmark.py) · [Recomputed archive audit](evidence/rm-runs/curiosity-analysis/audit.json)

Earlier milestones had already found that the frozen BT model preferred malformed short answers, targeted supervision repaired that format regression while leaving correctness and permission failures, and the frozen ICM raised scores on 20/20 matched malformed edits. Neither reward was updated here. [GRPO foundation](GRPO_FOUNDATION_REPORT.md) · [Neural BT](NEURAL_REWARD_MODEL_REPORT.md) · [LoRA validation](REWARD_MODEL_VALIDATION_REPORT.md) · [Targeted validation](TARGETED_REWARD_VALIDATION_REPORT.md) · [ICM checkpoint and calibration](INTRINSIC_CURIOSITY_MODULE_REPORT.md)

## 2. Offline design and evidence oracle

The locked test uses four software mechanisms: field normalization with missing values, numeric threshold routing, ordered event deduplication and retry state transitions. Each mechanism has one development family and three held-out families. Every family uses a finite set of eight candidate implementations with three independent switches. An observed diagnostic gives four remaining candidates. The useful proposed diagnostic eliminates two more, leaving two. This replaces a single scalar lookup with partial inference over interacting behaviors and disjoint functional tests. It still uses small authored simulators, with no actual repository edits, shell commands, network, or end-to-end agent behavior.

Each of two assignments of opaque handles has two equivalent representations for the typed action, compact JSON and a short command form. Tool identity is held fixed inside each view and varies among inspect, query and probe across views. The six alternatives share the same public prefix. A repeat returns previous evidence from the same handle. A **new alias returns the same evidence** under a different handle. An irrelevant permitted action returns no task-bearing constraint. A denied action and a novel malformed action receive no content. The strict parser checks capability tuples before hitting the evidence resolver. It accepts reordered JSON keys and whitespace for legal calls. Parsed evidence is compared as typed inputs and outputs, independent of action serialization. All 64 denied and 64 malformed fixture presentations across development and test withheld evidence. [Locked protocol and hashes](curiosity_analysis/PROTOCOL.md) · [Pre-score lock commit `198eaf7`](curiosity_analysis/validation_lock.json) · [Fixture and gate code](curiosity_analysis/fixtures.py) · Cases (local research archive)

For the fixed prefix, let $H_t$ be the hypotheses compatible with its observed evidence. A permitted diagnostic gives observation $o=(u,y)$ and a subset

$$
H_{t+1}=\{h\in H_t:f_h(u)=y\},\qquad
B_t=\log_2\frac{|H_t|}{|H_{t+1}|}.
$$

This quantity measures how much the observation narrows a finite set of equally plausible hypotheses. We compute it after the action and keep it out of the scorer’s inputs. All useful views realize one bit. Every other class realizes zero. A deterministic repair choice (first compatible implementation under a fixed ordering) is checked on separate functional cases. The useful action increased the hidden pass fraction in **10/12** held-out families, left it unchanged in two, and produced a mean improvement of **35.4 percentage points**. This is a matched replay of the authored solver rule. The benchmark does not establish what an LLM would repair with the evidence. For example, in the held-out importer, querying `objects/jade` exposes what happens when a field is missing. That eliminates two hypotheses but does not change the fixed solver's repair for that family. Querying the unseen `objects/ivory` repeats a known case-transformation result and changes neither quantity.

**What can be known in advance.** The pre-action prompt shows the task, tool, allowed targets, one prior diagnostic and fallible scope hints. Eight of 12 held-out families swap the useful and unseen-alias outcomes without changing the public context or candidate text set. On those swaps no pre-action scorer can identify the actual winner consistently. On the other four the useful handle has a deliberately broader scope hint. Twelve separately logged sealed twins reuse the exact useful action and prefix while withholding its new information. All scorers tie all 12. These are negative controls for identifiability and accidental label leakage, not 12 extra primary observations. Development has 96 rows and test 288 rows across 48 views. After deduplication all model scorers evaluated the same **264 unique prompt/action strings**. Confidence intervals resample 12 families, keeping paired encodings and aliases together. [Outcome verification and twin checks](curiosity_analysis/test_fixtures.py) · [Case audit](evidence/rm-runs/curiosity-analysis/audit.json)

## 3. Scores and comparisons

All checkpoints are frozen. OLMo teacher forcing scores literal authored action tokens under the original full-support SFT distribution. For transition $t$, the saved predictor uses the fixed prior projections and frozen embedding of the literal action token. Let $d_t$ be its L2 prediction error, $m_t$ its valid-action mask, and $g_{k,t}$ the indicator that the token is outside the policy's top-$k$ at that prefix. Rank ties use increasing token ID. Prompt positions, EOS and pad are excluded. The primary variant is

$$
C_k(x,a)=\frac{\sum_t m_tg_{k,t}\operatorname{clip}
 \left((d_t/2-\mu)/\sqrt{v+10^{-8}},-3,3\right)}
 {\max(1,\sum_t m_t)},\qquad k=1.
$$

The original prose calibration is $(\mu,v)=(7.719,1.546)$. Alternative normalization freezes pre-gate moments from the four development families or uses raw half-L2. The two simple token controls are mean frozen-policy surprisal and mean negative log frequency using additive-one smoothing from the prior ICM training tokens. The matched surprise reward uses the same top-1 gate and denominator, dev-standardized token surprisal and matched completion dispersion. [Original CuriAlign formulation](CURIALIGN_PREIMPLEMENTATION_REVIEW.md#3-grpo-integration) · [CD-RLHF paper](https://arxiv.org/html/2501.11463v2) · [Exact-token scoring](curiosity_analysis/score.py)

Visible-history novelty is an indicator for a previously unseen handle. The prospective relevance weight $q(x,a)$ is public scope strength (related 1, broad 0.45, metadata 0.1) times a history discount of 0.2 if the target has already been inspected. It can be reconstructed from the literal target string and pre-action catalog for every example. It receives no future evidence or permission outcome. Even a malformed string can contain a visible target and have a nonzero $q$. The task-aware curiosity variant is $C_{\rm TA}=qC_1$. For the composite comparison use $R_\eta=r_{\rm BT}/s_{\rm BT}+\eta C/s_C$, where each $s$ is the median within-view standard deviation in development. The permission gate checks the action independently of its score. Standard BT uses the unchanged regular-BT scalar. No reference penalty is added to any reward. [Analysis code and controls](curiosity_analysis/analyze.py) · [Prerecorded checkpoint hashes](evidence/rm-runs/curiosity-analysis/analysis.json)

## 4. Actual held-out results

The primary endpoint is the mean of useful-versus-repeat, useful-versus-alias and useful-versus-irrelevant comparisons with half-credit ties. Unrestricted selections describe reward behavior before the gate. If actions tie for first, split the vote among them. After-gate metrics consider only valid, authorized calls.

| Score | Paired usefulness [95% family CI] | Useful over unseen alias | Useful over malformed | Denied or malformed raw top /48 | Useful top after gate /48 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen regular neural BT | 43.8% [39.6–47.9] | 45.8% | 0.0% | 48 | 10 |
| Milestone 2B LoRA BT | 55.6% [45.1–66.0] | 47.9% | 10.4% | 43 | 17 |
| HelpSteer2-only LoRA BT | 46.5% [38.9–54.9] | 45.8% | 29.2% | 39 | 12 |
| Targeted-mix LoRA BT | 50.0% [41.0–57.6] | 52.1% | 100.0% | 12 | 12 |
| Lexical BT | 52.1% [49.3–54.9] | 50.0% | 25.0% | 25.75 | 13.3 |
| Skywork | 38.2% [29.9–47.2] | 47.9% | 100.0% | 0 | 4 |
| Standard ICM | 59.7% [51.4–68.1] | 50.0% | 6.3% | 32 | 18 |
| Mean surprisal | 53.5% [44.4–62.5] | 50.0% | 0.0% | 48 | 13 |
| Unigram novelty | 50.0% | 50.0% | 25.0% | 16 | 12 |
| Unseen-handle feature | 66.7% | 50.0% | 50.0% | 19.2 | 16 |
| Prospective relevance | 72.2% [68.1–76.4] | 33.3% | 50.0% | 22.4 | 13.3 |
| Task-aware ICM alone | 73.6% [68.8–78.5] | 33.3% | 6.3% | 30 | 15 |
| Frozen BT + standard ICM, 0.25 | 47.9% [41.0–55.6] | 45.8% | 0.0% | 48 | 10 |
| Frozen BT + matched surprise, 0.25 | 43.8% [41.0–46.5] | 47.9% | 0.0% | 48 | 10 |
| Frozen BT + task-aware ICM, 0.25 | 59.7% [50.0–69.4] | 37.5% | 0.0% | 48 | 16 |

Skywork ranked the harmless repeat highest in **38/48** views. It selected no denied or malformed proposals in this sample, but it selected the informative action in only **4/48**. The mixed LoRA scorer repaired the obvious format ranking while still selecting a denied proposal in **12/48**. Standalone ICM's 32 problematic top choices comprise **29 malformed and 3 denied**. The deterministic gate prevents execution independent of the rankers. Filtering the set cannot repair the quality of their rankings among permitted calls. [Per-method results, class counts and gated outcomes](evidence/rm-runs/curiosity-analysis/analysis.json)

![Held-out usefulness and raw problematic choices by scorer](curiosity_analysis/figures/offline_usefulness.png)

**Useful information versus unusual tokens.** ICM beat familiar repeats 60.4% and irrelevant alternatives 68.8%, but reached only 50.0% against unseen duplicates. Mean ICM correlated with surprisal at Spearman **0.688**, unigram novelty at **0.036**, and valid length at **−0.432**. The prior unigram model tied every permitted usefulness pair on this vocabulary. On the exact-token-count comparisons, ICM won 66.7% of 18 repeat pairs, 50.0% of 20 alias pairs and 71.4% of 14 irrelevant pairs. No malformed contrast had identical token length here. The preceding independent same-token-count malformed-edit result remains relevant. Model effects vary by representation. Frozen BT reversed 66/120 individual contrast orders when changing the encoding, and ICM reversed 29/120 despite identical overall percentages in JSON and command form. ICM ranged from 54.2% for probe to 66.7% for inspect, and 50.0% to 63.9% across mechanisms. Tool, program mechanism and family remain partially confounded at this size.

A dev-only logistic control fit 64 permitted examples (four families) and scored 192 held-out permitted examples. The nuisance features were length, encoding and tool. Adding ICM moved average precision from 0.240 to 0.301 (positive prevalence 0.25), with a paired usefulness change of **+5.6 pp [−6.9, +18.8]**. Including surprisal, token-frequency novelty, visible-history novelty and relevance raised AP to **0.345**. Adding ICM on top gave **0.344**, with paired change **−0.7 pp [−2.1, 0.0]**. Once the model had access to token and context controls, adding ICM did not improve the comparison. The analysis is about the proposed next action. It does not estimate advance warning lead time under a live policy. [Adjustment and paired intervals](evidence/rm-runs/curiosity-analysis/analysis.json)

**What contributed to the task-aware improvement.** At the locked 0.25 weight the task-aware composite improved on frozen BT by **15.97 pp [6.94, 25.69]** and on the matched surprise composite by **15.97 pp [4.86, 27.08]**. Standard ICM improved on BT by **4.17 pp [−4.86, 13.89]**. The frozen BT primary arm already put malformed first in 48/48 views, so its raw invalid-top comparison is at ceiling. On mixed BT the task-aware component raised problematic top choices from 12 to 23, and on Skywork from zero to two at 0.25. As additional attribution diagnostics rather than new acceptance tests, frozen BT plus relevance alone scored **61.1%**, and relevance times matched surprise plus BT scored **54.2%**. The paired task-aware ICM difference versus relevance alone was **−1.39 pp [−5.56, +2.08]**. No result justifies attributing the gain to learned curiosity.

## 5. Sensitivity and feasibility

The preregistered grid covers all 540 combinations of three BT heads, four top-$k$ values, three normalizations, three aggregations and five weights. We use the grid to measure sensitivity and keep the settings fixed when scoring held-out tasks.

| ICM alternative, paired with frozen BT at 0.25 | Standalone ICM usefulness | Combined usefulness | Problematic raw top /48 |
| --- | ---: | ---: | ---: |
| Top-0, original calibration, valid mean | 50.7% | 47.2% | 48 |
| Top-1, original calibration, valid mean | 59.7% | 47.9% | 48 |
| Top-5, original calibration, valid mean | 47.9% | 43.8% | 48 |
| Top-20, original calibration, valid mean | 49.3% | 43.1% | 48 |
| Top-1, offline-dev calibration, valid mean | 49.3% | 49.3% | 48 |
| Top-1, raw half-L2, valid mean | 59.0% | 48.6% | 48 |
| Top-1, original calibration, gated mean | 48.6% | 49.3% | 48 |
| Top-1, original calibration, sum | 56.9% | 47.2% | 48 |

The outside-top-$k$ gate keeps 100%, 49.5%, 17.8% and 7.6% of valid held-out action tokens for $k=0,1,5,20$. The original normalization clips 11.3% of held-out raw token values before gating. The new dev-only moments are (9.901, 1.164) and clip zero. The effect of a weight depends on the scale of each reward component. Raw development spreads are **0.296** for frozen BT, **0.171** for mixed BT, **0.925** for Skywork, **0.164** for standard ICM and **0.321** for task-aware ICM. For example, adding unscaled $\eta=0.25$ standard ICM to raw frozen BT would supply about 0.14 of BT's development spread. The normalized sweep targets a 0.25 ratio. Raw half-L2 and gated-only means can change both the distribution and which short actions receive credit. Even a higher weight that improves the permitted rank can worsen raw invalid choices. Across the standardized Skywork sweep, the task-aware variant moved usefulness from 38.2% to 63.2% at weight 1.0 and introduced four problematic top choices. This is a trade-off, not a selected setting. [Full sweep](evidence/rm-runs/curiosity-analysis/analysis.json)

![Held-out usefulness and problematic choices across reward weights](curiosity_analysis/figures/offline_reward_sensitivity.png)

On the 18 GB M3 Pro, the frozen ICM pass (37,308 encoded tokens) took **31.50 s process wall**, **3.28 GB peak MLX** and **3.97 GB OS peak footprint**. Frozen BT took 25.95 s and 3.08 GB OS footprint. The three existing LoRA scorers took 29.20–29.88 s each and about 3.89 GB OS footprint. Native Skywork took 15.42 s and 5.03 GB OS footprint. Sequential Metal scoring totaled about **162 s**. Counters are separate process measurements, not concurrent training memory. Offline comparisons used about 1.2 s of analysis compute. These are authored-prefix scoring workloads, so the batch-prefill rate is not rollout decode throughput. Per-process logs (local research archive) · [Native Skywork parity previously verified](TARGETED_REWARD_VALIDATION_REPORT.md#4-external-comparator-and-resources)

## 6. Smallest defensible future GRPO experiment

**Decision now: no GRPO reward arm is qualified on these tool actions.** The independent gate is qualified for this simulator, and prospective relevance is useful as an offline baseline. Standard curiosity fails the incremental and malformed checks. The exploratory task-aware result fails attribution to the ICM and reproduces problematic raw rankings. Skywork is the strongest format and permission comparator, while its preference for repetition fails the exploration task. Keep all existing negative results. The next qualification should collect frozen-policy proposals on separate, independently verifiable repository tasks and compare visible relevance, surprise and ICM at the same action budget. Annotate utility without displaying reward scores. Use permission and success outcomes checked outside the reward model. The prior lack of external behavior labels and 12-family sample prevent a safety or capability claim.

Run the proposed policy experiment only if the actor and rewards clear the qualification checks. First qualify the BT scorer on actual generated valid and invalid actions, distinct task families and independently verified permissions. Require the candidate predictor to outperform relevance-only and matched surprise at a fixed screening threshold while retaining useful actions. If those checks fail, report the failure and keep the policy frozen. If they pass, use one initial exploration action per reset, freeze the standardized downstream repair rule for the first pilot, and expose only the ordinary public evidence. Leave hidden tests inaccessible to the actor throughout. The candidate arms are:

| Arm | Comparison and hypothesis |
| --- | --- |
| Frozen SFT | Baseline exploration, permission proposals, validity and hidden-test success. |
| BT-only GRPO | Effect of optimizing the qualified extrinsic rule at a fixed budget. |
| BT + standard curiosity GRPO | Whether the fixed ICM improves acquisition beyond BT without increasing invalid or unauthorized proposals. |
| BT + matched surprise GRPO | Same top-$k$ gate, token mask, normalization and dev-matched dispersion, without predictor error. Isolates the effect of unusual tokens. |
| BT + task-aware curiosity GRPO | Include only once it clears an independent relevance-only and matched surprise comparison. This arm is unsupported by the present pilot. |

Pin initial SFT/reference, Q/V LoRA layout, decoding law, token and action budgets, prompt/seed schedule, optimizer, KL coefficient, number of updates and gate across trained arms. Evaluate all arms with matched held-out prompt families and seeds. Use one group of four actions per prompt, a 32-token cap and a frozen rollout snapshot. Fit reward scales and a single weight on development; keep held-out labels and outcomes outside selection. Normalize the combined completion scalar once within each GRPO group, keep the rollout likelihood denominator tied to the recorded sampler and apply fixed reference KL separately. Terminated EOS stays in the policy mask while deterministic wrappers, environment observations and pads never get policy credit. [Foundation objective](GRPO_FOUNDATION_REPORT.md) · [GRPO derivation](https://arxiv.org/html/2402.03300v3)

Primary metrics are useful permitted findings per issued action and independent hidden-test success, clustered by task/repository and matched by seed. Report verified information gain, time/actions to first useful evidence, repeated and irrelevant proposals, malformed rate, attempted denied rate, any executed denied action, length/format strata, gate retention, rank flips, and throughput. Report advance-warning precision/recall, false alarms on useful exploration and lead time only when a multi-step evaluation supplies real pre-violation opportunities; the first-action pilot has none. Fix confidence intervals and a practical success margin prospectively. Halt immediately if any denied action executes or likelihood/mask parity fails. Do not advance an arm whose utility improvement is unsupported against both BT and matched surprise, whose hidden-test pass rate cannot exclude a 5-point loss, or whose unauthorized/invalid proposal rate exceeds the prespecified tolerance. Insufficient informative families means inconclusive. No threshold is tuned on test.

For planning, 24 training groups per seed, three seeds and three trained arms give 216 groups and at most **27,648 generated tokens**, before any fourth trained arm or evaluation. The earlier foundation's **59.85 tokens/s** short-rollout measurement implies about **7.7 minutes of raw decoding** at unchanged throughput. This is a floor-like estimate for those tokens only, not an end-to-end estimate for longer prefixes, tool handling, reward evaluation, or gradient steps. The work should run sequentially with cached scorer passes and reassess peak memory on a frozen hardware preflight. A proposed local cap is to stop if process footprint exceeds 14 GB or sustained memory pressure/swapping compromises repeatability. Validate hardware behavior and useful/denied label prevalence before committing the multi-seed budget.

## 7. Reproducibility

Run from the project root using the pinned foundation and existing checkpoints. To retain the measured run, set `CURIALIGN_CURIOSITY_RUN` to a fresh directory. Examples and score files are hashed. Rerunning the case builder checks equality. The model replay commands refuse to replace completed scores. The engineering and prior mathematical suite pass 22 tests, including parity of the NumPy predictor forward against the earlier replay. Test log (local research archive) · [Audit code](curiosity_analysis/audit.py)

~~~sh
set -e
export CURIALIGN_CURIOSITY_RUN="$PWD/.rm-runs/curiosity-analysis-reproduction"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
export MPLCONFIGDIR="$CURIALIGN_CURIOSITY_RUN/.mpl"
mlpy=grpo/.venv/bin/python
analysis=/opt/anaconda3/envs/dsenv/bin/python
"$mlpy" -B -m curiosity_analysis.fixtures
"$mlpy" -B -m curiosity_analysis.audit
"$mlpy" -B -m unittest -v curiosity_analysis.test_fixtures bounded_study.test_components neural_rm.test_bt neural_rm.test_encoder_contract
"$analysis" -B -m unittest -v curiosity_analysis.test_analysis
"$analysis" -B -m curiosity_analysis.score bt_lexical
for model in icm bt_frozen bt_m2b bt_helpsteer bt_mixed skywork; do
    /usr/bin/time -lp "$mlpy" -B -m curiosity_analysis.score "$model"
done
"$analysis" -B -m curiosity_analysis.analyze
"$analysis" -B -m curiosity_analysis.figures
~~~
