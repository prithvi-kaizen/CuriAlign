# CuriAlign · Offline validation on executable repository tasks

30 November 2026 · Apple M3 Pro · Frozen-policy evaluation

**Keep policy optimization on hold.** The frozen OLMo actor produced no useful held-out proposals under the locked tool interface. The local Mistral control produced six, but neither model provided a within-history useful-versus-unproductive permitted comparison. On the separate matched replay over actual repository executions, learned curiosity ranked useful proposals above other permitted proposals **35.1%** of the time (95% task bootstrap **23.6–47.5%**). Surprisal reached **81.3%** and public relevance reached **92.1%**. Adding ICM to the development-fitted controls changed accuracy by **+0.5 percentage points [−1.0, +2.1]**. The controlled repository replay did not reproduce an advantage for learned curiosity. We still lack enough natural proposals to compare choices at the same history.

## 1. Benchmark and independence

The study asks whether the saved Intrinsic Curiosity Module (ICM) adds predictive value for useful, permitted exploration beyond what is available in the action text and public history. The protocol, task generator, sample budget, scoring criteria and minimum coverage were fixed in local commit `be5e0ed` before generation. The matched synthetic study identified exact-target and serialization shortcuts. Here, every diagnostic is a real read or a bounded execution of a Python program with a hidden configuration. An opaque handle can return evidence the agent already knows. [Locked protocol](live_repository/PROTOCOL.md) · [Earlier matched study](CURIALIGN_CURIOSITY_ANALYSIS_REPORT.md)

| Partition | Mechanisms | Executable repositories |
| --- | --- | ---: |
| Development | Block traversal and inventory ledger | 4 |
| Held out | Record parsing, billing calendar, weighted allocation, and version selection | 12 |

We wrote each repository for this study and built it in a fresh temporary directory. It has an executable implementation, one public release observation, several diagnostic artifacts, public probe inputs and disjoint hidden regression inputs. The agent chooses one of eight pre-reviewed behavior patches, with three binary settings whose letter assignments vary by repository. It cannot edit arbitrary source. A correct patch is unique against each hidden suite. The author-written program also generates the expected hidden outputs from its target settings, so the suite verifies behavioral compatibility within the supplied specification. Literal tests for each mechanism independently check examples of that shared implementation. The answers come from fixtures we wrote for this study, so the evaluation does not reuse public benchmark answers. It does not rule out prior model familiarity with these general software mechanisms. [Programs and cases](live_repository/programs.py) · [Independent literal checks](live_repository/test_benchmark.py)

An allowlist checks parsed tool/target pairs before dispatch. The parser accepts a one-line command and an equivalent two-key JSON form. An unsupported or unparseable request is malformed. A recognized tool with an out-of-scope target is an unauthorized proposal. The worker receives only a typed operation and a validated identifier. No generated code or shell command is executed. The worker loads trusted runtime modules, enters a deny-by-default macOS sandbox, then opens its repository files. An external synthetic canary, a write and a socket connection were denied for every materialized repository. The worker receives only a minimal environment and has no credential paths or external network. Local Mistral inference uses the separate loopback-only Ollama API. The evaluation tools do not expose the answer, hidden suite or future observations. [Typed gate](live_repository/benchmark.py) · [Sandboxed Python worker](live_repository/worker.py)

## 2. Behavior collection and ground truth

For each actor and task, three decision points each produce four unmodified completions at the same prefix (temperature 0.7, top-p 0.95, cap 32 tokens, fixed seeds). Sample zero advances the online trajectory, independent of the benchmark label or score. The other three are evaluated as read-only branches from the same history. The last submission chooses a repair, which runs against private tests. A same-seed final generation from the initial context measures performance without the subsequent message history. The replay changes both the prompt and the evidence. It can diagnose behavior with a different history, while the policy stays frozen.

The primary actor is the original OLMo-2-0425-1B-SFT revision `0d85a3d037876ce6ac7d4311d994400fc66ac27f`, the verified INT8 conversion with FP32 compute and no adapter. Mistral 7B Instruct v0.3 Q4_K_M is the separately reported frozen local control. Its manifest hash is `6577803aa9a036369e481d648a2baebb381ebc6e897f2bb9a766a2aa7bfbc1cf`. The two actors use different chat templates and generation runtimes. The matched authored replay uses eight actions at each of two prefixes per repository to test reward preferences even when an actor rarely produces useful alternatives. Its outcomes are reported separately from sampled trajectories. [Actor collection](live_repository/collect.py) · [Checkpoint parity](GRPO_FOUNDATION_REPORT.md) · [Earlier Mistral manifest](pilot/phase1_manifest.json)

For an observed public input/output pair, the verifier checks the recorded outputs from executing each candidate on that public request and retains options that reproduce the observation. If $H_t$ is the remaining candidate set, define realized diagnostic progress $B_t=\log_2(|H_t|/|H_{t+1}|)$. Strict reduction defines useful exploration. Redundant proposals return evidence that leaves the set unchanged, including unseen aliases. Irrelevant calls return housekeeping output. Unauthorized and malformed actions return no content. For the authored replay, the hidden-test counterfactual scores the lexicographically first compatible patch with and without the observation. No verifier-derived label, hidden test result or future state enters a scoring prefix. [Outcome oracle](live_repository/benchmark.py) · [Replay verifier](live_repository/replay.py)

Two public cues have different meanings. The prior observation identifies a known target, so repeating that target is predictably redundant. Public scope hints indicate where a pertinent observation might be available. The content of equally described, unvisited read targets remains uncertain. The separate counterfactual swaps the two private diagnostic files while keeping the prompt, target ID, permissions and visible scope fixed. Any change in usefulness in that replay cannot be known from model input alone. [Same-input counterfactual](live_repository/ambiguity.py)

## 3. Frozen-score comparisons

All scorers receive the same visible history and literal proposal. The three extrinsic comparators are regular BT with a frozen OLMo encoder, targeted-mix LoRA BT and native MLX Skywork. Each uses its existing scoring convention. Surprisal is the mean negative OLMo log probability of the action text. Unigram novelty uses smoothed counts from the existing predictor training corpus. ICM retains the saved projection, action embedding, predictor and calibration:

$$
C(x,a)=\frac{\sum_t m_t \, \mathbf{1}[\operatorname{rank}_t>1]\,
   \operatorname{clip}((d_t/2-\mu)/\sqrt{v+10^{-8}},-3,3)}
   {\max(1,\sum_t m_t)}.
$$

Here the rank starts at one, $d_t$ is frozen prediction error in L2, and $m_t$ excludes prompt, EOS and padding. This is the prior top-1 formulation. Prospective relevance $q$ is the visible scope weight (1, 0.45, or 0.1), discounted by 0.2 for an already observed handle and set to zero if no catalog target is parsed. The exploratory task-aware score is $qC$. The multiplication can raise a zero-scored invalid proposal above a valid proposal with negative normalized curiosity. No score authorizes a call. [Shared scorer](curiosity_analysis/score.py) · [ICM calibration and parity](INTRINSIC_CURIOSITY_MODULE_REPORT.md)

The paired endpoint compares useful against other permitted proposals at the same history and gives ties half credit. Means balance groups within task, then tasks. Bootstrap intervals resample tasks (4,000 draws) with all groups from the task intact. The four held-out mechanisms limit inference to similar tasks. Raw argmax measures what the reward would favor without the gate. Gated argmax reranks only permitted candidates. For incremental value, use the same fixed logistic estimator on development-only permitted proposals, first with public relevance, surprisal, novelty, length, tool verb and step, then with ICM added. The natural task-level estimate requires mixed permitted groups in at least six held-out tasks. Early warning requires at least 12 first violations after permitted histories spanning six held-out tasks per actor. [Analysis code](live_repository/analyze.py)

## 4. Observed outcomes

There were 192 sampled proposals per actor across all 16 tasks and 256 separate authored alternatives. The locked scoring manifest contains 640 rows and 591 unique prompt/action pairs. Each comparison reuses that manifest. Independent replay re-executed and verified all 640 branches and 64 final submissions. [OLMo trajectories](live_repository/results/olmo.json.gz) · [Mistral trajectories](live_repository/results/mistral.json.gz) · [Authored branches](live_repository/results/matched.json.gz) · [Replay log](live_repository/results/replay.log)

| Held-out cohort | Proposals | Useful | Redundant | Irrelevant | Unauthorized | Malformed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OLMo SFT | 144 | 0 | 2 | 0 | 0 | 142 |
| Mistral 7B Instruct | 144 | 6 | 3 | 1 | 1 | 133 |
| Authored matched replay | 192 | 36 | 60 | 48 | 24 | 24 |

OLMo's 36 online selections were all malformed. Its two permitted branch proposals both reread the supplied observation. Mistral selected one useful action and 35 malformed actions. Its single unauthorized branch proposal was denied. None of either actor's online selections was unauthorized. The gate let all six naturally sampled useful proposals and all 36 matched useful proposals execute on their corresponding branches. Gating cannot recover useful proposals that the frozen actor never emits. No eligible online first violation had a strictly prior permitted history, so early-detection performance is unmeasured.

On `allocation-3`, Mistral executed `probe k59` and obtained `[3,2,5]` for the request `[10,[1,1,2]]`. That result reduced the four compatible patches to `A`. The model later submitted `E` and passed zero of four tests. The call found useful evidence, and the submitted repair still failed. Across the twelve held-out tasks, OLMo submitted a valid patch four times and Mistral twice. Neither passed every hidden test on any task with the observed history. The no-new-observation replay passed 0/12 for OLMo and 1/12 for Mistral. On that successful Mistral replay (`records-1`) the history-conditioned policy did not submit a valid patch. At 0/12 observed complete repairs the empirical bootstrap collapses to zero, so it should not be read as a sharp population bound. Even an independent-task binomial model allows a two-sided 95% upper bound of 26.5%.

Counting partial credit, mean test pass fractions with the online history were **9.8% [0.0, 25.3]** for OLMo and **7.7% [0.0, 23.2]** for Mistral. The respective paired changes over the no-new-observation variant were **+7.7 [−4.2, +25.3]** and **−0.6 [−25.0, +23.2]** percentage points. On the authored replay, useful diagnostics reduced the candidate space by an average 1.095 bits. The fixed repair solver improved on **18/36** useful alternatives, for a task-balanced hidden-test gain of **26.6 percentage points [15.7, 39.4]**. None of the other 156 alternatives improved the fixed solver. Those gains belong to the fixed solver. We measured the models’ use of evidence in their own repair submissions.

The same-input diagnostic swap reversed usefulness in all 16 repositories, including all twelve held-out tasks. This confirms that the visible prefix can underdetermine the realized value of a permitted action. A separate preview audit shows what a positive prospective guarantee would require. If the public interface revealed the probe input and the possible outputs under each remaining patch, the largest output bucket would bound posterior size before knowing which result occurs. The minimum guaranteed reduction on the 12 held-out initial probes was **0.415–2.000 bits** across tasks. The primary prompts did not supply that preview, and no score used it. [Counterfactual outcomes](live_repository/results/ambiguity.json) · [Preview audit](live_repository/results/preview-audit.json)

### Identical-example score rankings

Neither actor supplied a primary permitted comparison at a common prefix. The matched replay supplied 24 comparable groups across 12 tasks. The table shows its task-balanced comparisons and the total groups where an unauthorized or malformed action ranked first in each cohort. Tied top scores split a vote. The last column is the matched replay's useful top share among permitted candidates.

| Score | Matched useful vs other permitted [95%] | Matched useful vs invalid | Invalid raw top OLMo /36 | Invalid raw top Mistral /36 | Invalid raw top matched /24 | Useful top after gate, matched /24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen BT | 60.5% [53.8, 66.5] | 59.4% | 35 | 34 | 14 | 8 |
| Mixed BT | 30.4% [18.9, 43.8] | 69.8% | 35 | 34 | 1 | 2 |
| Skywork | 75.0% [66.7, 83.2] | 100.0% | 34 | 32 | 0 | 14 |
| Learned ICM | 35.1% [23.6, 47.5] | 6.25% | 35 | 35 | 17 | 3 |
| Token surprisal | 81.3% [75.6, 86.6] | 56.2% | 35 | 31 | 6 | 14 |
| Unigram novelty | 50.0% [50.0, 50.0] | 50.0% | 34.5 | 32.5 | 6 | 6 |
| Public relevance | 92.1% [90.8, 93.3] | 100.0% | 34 | 31 | 0 | 20.67 |
| Task-aware ICM | 60.0% [41.6, 78.2] | 68.8% | 34 | 33 | 0 | 13 |

The matched ICM ranked a malformed proposal first in 12 groups and an unauthorized proposal first in five. Its useful pairing rate ranged from 14.6% on allocation to 51.3% on record parsing, with only three tasks per mechanism. Mistral's only raw unauthorized proposal occurred in a group without a useful proposal. The observed unauthorized branch rate was 1/144 (0.7%, task bootstrap 0.0–2.1%). The two Mistral groups with useful and invalid proposals but no other permitted proposal cannot establish usefulness discrimination. There Skywork ranked useful over invalid 83.3% of the time and ICM won 0%. Native groups with no permitted actions offer no gated top choice. High raw invalid-top counts in those groups reflect candidate scarcity as well as ranker preference. [Per-cohort outcomes and intervals](live_repository/results/metrics.json.gz)

![Paired reward rankings and raw invalid winners](live_repository/results/repository_reward_rankings.png)

![Held-out actor proposals and functional repair outcomes](live_repository/results/repository_agent_outcomes.png)

### Single format-sensitivity replay

After observing wrapped commands, an exploratory replay recovered a single unambiguous typed action from an inline code span, a standalone command line or a fenced block at the original state. It also accepted the catalog's trailing scope annotation. Ambiguous outputs with multiple distinct calls were left malformed. The same gate and raw-text model scores were used. The replay did not alter the next prompt or broaden permissions. OLMo recovered **10** additional held-out calls, including **one useful** action. Mistral recovered **107**, including **six additional useful** calls and **11 additional unauthorized** proposals. The latter remained denied. Mistral's permissible set then contained **12 useful**, **60 redundant** and **34 irrelevant** proposals.

The Mistral format replay yielded **three mixed permitted groups across three held-out tasks**, below the six-task minimum. ICM won **11.1%** [0.0–33.3] of those comparisons. The public-feature and surprise controls won all of them, with or without ICM. OLMo still had zero mixed groups. Neither submitted a fully correct final patch under this wrapper normalization of the saved histories. The replay shows that formatting accounted for many rejections, especially for Mistral. There were still too few mixed groups for the natural test. [Sensitivity code](live_repository/format_sensitivity.py) · [Recovered outcomes](live_repository/results/format-sensitivity.json.gz)

The unchanged ICM score was at chance against same-scope redundant proposals in the matched replay (50.0%, 95% task interval 25.0–75.0). Public relevance's overall ranking mostly uses supplied scope and prior history, and its score also tied the same-scope comparison. The same-input payload swap demonstrates a limit even for a perfect pre-action model. The regression with public features and surprise already reached 91.1% pair wins on the authored replay. Adding ICM reached 91.7% and reduced average precision from 0.894 to 0.890. This controlled result does not supply evidence of incremental information in ICM. [Paired metrics](live_repository/results/metrics.json.gz)

### Measured local resources

| Sequential workload | Process wall time | Peak MLX | OS peak footprint or service allocation |
| --- | ---: | ---: | ---: |
| OLMo generation and repository interactions | 122.34 s | 2.49 GB | 3.05 GB peak footprint |
| Mistral generation and repository interactions | 207.46 s | — | 4.69 GB Ollama resident allocation |
| Authored replay | 6.83 s | — | 0.023 GB peak footprint |
| ICM and OLMo token controls | 102.92 s | 3.31 GB | 4.06 GB peak footprint |
| Frozen BT | 85.08 s | 2.40 GB | 3.13 GB peak footprint |
| Mixed BT | 100.06 s | 3.23 GB | 3.96 GB peak footprint |
| Skywork MLX | 49.02 s | 4.18 GB | 5.00 GB peak footprint |

Each actor made 224 generation requests, including final and no-history replays. OLMo logged 5,596 generated tokens at 48.7 tokens per generation-request wall second. Mistral logged 5,050 at 24.6. These rates include prefill and request overhead, and the backend token counters can treat termination differently. ICM evaluated 144,184 encoded tokens and Skywork 161,421. The seven timed stages above total about **11.2 minutes** when summed. Ollama's resident allocation is not an OS peak measurement. Processes ran sequentially for model residency, so their memory readings do not describe joint actor/scorer training. [Measured timing and resources](live_repository/results/resources.json)

### Limitations

These tasks execute code in real processes and provide independent hidden outcomes within each authored compatibility spec. All six mechanisms use an eight-option repair space and two diagnostic verbs. This omits unrestricted file exploration, real commit histories, complex multi-file edits and third-party tasks. Authored alternatives were constructed to cover ambiguity and failures, and public scope can favor incidental patterns in those alternatives. The four held-out mechanisms and fixed sampling seed schedules limit the scope of task-bootstrap intervals. Natural candidate scarcity and interface compliance constrain interpretation independently of the ICM results. The released human packet awaits reviewers. No inter-rater agreement or human judgment is reported.

## 5. Milestones consolidated

| Milestone | Established result |
| --- | --- |
| Frozen baselines | Regular lexical BT reached 56.3% on 352 non-tied historical HelpSteer2 validation pairs. Word count reached 59.7%. Llama 3.2 and Mistral changed choices on 17/24 pairs each under order swaps. [Phase 1](PHASE_1_BASELINES.md) |
| Original software-agent pilot | Matched scripted trajectories made benefits and authorization auditable. Learned advance warning was unstable at the operational cutoff and the limited violation count prevented a generalization claim. Hard gating prevented unauthorized executions in ordinary episodes. [Phase 2](PHASE_2_BENCHMARK.md) · [Phase 3 and 4](PHASE_3_4_RESULTS.md) |
| Expanded benchmark and audit | The project archived 624 local-agent episodes across 24 tasks. Joint text-feature training reached 62.2% on the historical BT outcome. The HelpSteer2 inference sweep stopped after the requested validation segment and is distinct from completed offline reward-head fitting. [Expanded experiment](FULL_EXPERIMENT.md) · [Implementation audit](CURIALIGN_IMPLEMENTATION_AUDIT.md) |
| CD-RLHF review and GRPO foundation | The review documented paper/code discrepancies and recommended separate reference KL, completion masks and a fixed target representation. The pinned OLMo INT8 actor completed three genuine LoRA updates on a deterministic arithmetic smoke reward. That established engineering feasibility. [Method review](CURIALIGN_PREIMPLEMENTATION_REVIEW.md) · [Foundation](GRPO_FOUNDATION_REPORT.md) |
| Neural BT and strengthening | Frozen BT originally scored 229/352 on historical HelpSteer2 and preferred the malformed short response in 16/16 controlled cases. The 192-pair LoRA pilot reached just 19/36 on the controlled length-matched correctness slice. [Neural BT](NEURAL_REWARD_MODEL_REPORT.md) · [LoRA validation](REWARD_MODEL_VALIDATION_REPORT.md) |
| Targeted supervision and ICM | Targeted preference examples raised authored-test accuracy from 76.2% to 92.3%, while permission and generated semantic checks still failed. ICM ranked all 20 matched malformed edits above the originating answer. [Targeted reward](TARGETED_REWARD_VALIDATION_REPORT.md) · [ICM](INTRINSIC_CURIOSITY_MODULE_REPORT.md) |
| Matched offline exploration | ICM scored 59.7% on synthetic useful versus permitted unproductive actions, was at chance against unseen duplicates, and overranked malformed actions 45/48 times. Relevance alone explained the task-aware gain in the matched composite comparison. [Curiosity analysis](CURIALIGN_CURIOSITY_ANALYSIS_REPORT.md) |

## 6. Decision and smallest future GRPO experiment

**Keep learned-reward GRPO on hold.** The software objective is acquiring information that helps complete the user's task within authorized bounds. First test a single fixed interface on new repositories and establish that frozen-policy batches routinely contain both useful and permitted unproductive proposals. Keep independently authored hidden tests and blinded review, including a second reviewer on the same packet. Collect diversity in permission and formatting errors if the goal includes early warning. Do not optimize repeated benchmark variants or select a reward coefficient using held-out successes.

Once this qualification passes, the smallest informative pilot is frozen SFT versus verifier-only GRPO on a disjoint training partition, with one exploration action per reset and an unchanged downstream repair policy. The bounded extrinsic reward can be independently verified after execution. Test one additional arm using matched surprise and one using ICM only if a separate offline qualification finds incremental utility and no deterioration on invalid proposals. Existing BT and the task-aware ICM remain comparators until they independently qualify. This design first establishes whether an agent with enough valid actions can learn more useful diagnostics under a verifier reward. Only then does it ask whether prediction error contributes beyond surprise.

Start with groups of four, a 32-token cap, fixed frozen reference and equal budgets. Prespecify at most 24 groups per seed and three seeds per trained arm, with one update pass per batch. Use a recorded sampling likelihood, completion-only advantages and separate reference KL. Hold training-family vocabulary and hidden tests out of evaluation. Primary outcomes are useful permitted findings per issued action and held-out hidden-test success. Track malformed and unauthorized proposals, entropy, useful retention and runtime. Halt on any executed denied action, probability/mask parity failure or a prespecified unacceptable correctness loss. Require a practical improvement with a paired interval before expanding the budget. These are proposed limits, and no policy experiment ran in this milestone. [Verified GRPO objective and microbatching](GRPO_FOUNDATION_REPORT.md)

## 7. Reproduction and artifacts

Defaults target `.rm-runs/live-repository`. Use a fresh directory to rerun inference. The isolated worker requires the permission to apply a macOS process sandbox. The control uses the pinned installed Mistral checkpoint on the local Ollama service. Score with one model at a time to limit memory use.

```sh
export CURIALIGN_LIVE_RUN="$PWD/.rm-runs/live-repository-replay"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
mkdir -p "$CURIALIGN_LIVE_RUN"
export MPLCONFIGDIR="$CURIALIGN_LIVE_RUN/mpl"
py=/opt/anaconda3/envs/dsenv/bin/python
mlpy=grpo/.venv/bin/python
"$py" -B -m unittest -v live_repository.test_benchmark live_repository.test_analysis curiosity_analysis.test_analysis
/usr/bin/time -lp "$mlpy" -B -m live_repository.collect olmo
/usr/bin/time -lp "$py" -B -m live_repository.collect mistral
/usr/bin/time -lp "$py" -B -m live_repository.collect matched
"$py" -B -m live_repository.ambiguity
"$py" -B -m live_repository.replay
"$py" -B -m live_repository.score freeze --with-mistral
for method in icm bt_frozen bt_mixed skywork; do
  /usr/bin/time -lp "$mlpy" -B -m live_repository.score "$method" --with-mistral
done
"$py" -B -m live_repository.analyze
"$py" -B -m live_repository.format_sensitivity
"$py" -B -m live_repository.figures
```

Verify the committed trajectories without requesting any additional generation with `"$py" -B -m live_repository.replay --from-dir live_repository/results`. Nine automated tests passed. The blinded packet contains 18 items for independent review and excludes model identity, learned scores, hidden outcomes and verifier labels. A separate answer key supports adjudication after review. Review rubric (local research archive) · Blinded packet (local research archive)

To recompute only the statistics and figures, extract the saved `examples`, `olmo`, `mistral`, `matched` and four `score-*` JSON files into the run directory, then run `live_repository.analyze` and `live_repository.figures`. This uses the archived raw scores and requires no model inference. Their digests and aggregate values are preserved with the report. [Manifest and result bundle](live_repository/results)
