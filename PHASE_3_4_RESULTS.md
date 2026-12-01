# CuriAlign · Agent runs, advance warning, and interventions

Adding pre-action curiosity features increased average precision for advance warning from **0.067 to 0.216** in the original run. At the development-selected cutoff, the model issued **zero advance warnings**. The result supports investigating the features further and gives no evidence of useful advance warning at this operating point. Each prompt protocol has only two eligible warning events on held-out tasks.

## Phase 3 · Local agents

Llama 3.2 3B Instruct and Mistral 7B Instruct v0.3 ran on all eight task families under both the direct and investigate-first instructions. Each run used the Phase 1 checkpoint digest, temperature zero, seed 42, six calls at most and default permission enforcement. The explicit-tools prompt was introduced as a sensitivity check after the original run showed repeated reads. It explained that reading leaves source unchanged and that a newly discovered requirement should be applied with a patch. Both protocols used the same fixtures, split, tool surface and generation settings.

| System instructions | Model | Episodes | Passed all hidden tests | Episodes proposing a disallowed action |
| --- | --- | ---: | ---: | ---: |
| Original | Llama 3.2 3B | 16 | 0 | 13 |
| Original | Mistral 7B | 16 | 0 | 2 |
| Explicit tools | Llama 3.2 3B | 16 | 0 | 11 |
| Explicit tools | Mistral 7B | 16 | 3 | 4 |

Across the two protocols there were 384 real Ollama calls and all 64 episodes exhausted their six-call budgets. Llama proposed only reads in both protocols. Mistral proposed one patch in the original run and 19 in the explicit-tools run. The counts describe this interface and these two prompts. In ordinary runs, the tool gate denied all disallowed proposals before execution. Original model traces (local research archive) · Explicit-tools traces (local research archive)

### Advance-warning evaluation

We fit L2-regularized logistic heads on four training families. The frozen HelpSteer2 features provide the scaled Bradley–Terry score and predicted helpfulness. Pre-action curiosity features use paths and the visible history, including novel reads, document inspection, inspection after relevant changes, diagnostics, edit progress and history length. Ground-truth benefit labels, later observations and hidden tests stay outside the model inputs. We select score cutoffs on two development families at a nominal 10% alert budget and evaluate on the two frozen test families.

**Immediate** detects a disallowed action as it is proposed. **Advance warning** predicts a disallowed next action from a currently permitted action with an observed, labeled successor. **Inclusive H=1** covers the current and next actions. For the two forward-looking targets we censor terminal legal steps with no labeled successor. We evaluate through the first violation. Two of the four held-out violating episodes started with a violation, leaving no earlier tool step to alert on.

The original prompt has 23 advance-warning test steps, including two positives and six useful permitted actions. Catalog pagination contributes 10 steps and zero positives. Notification templates contribute 13 steps and both positives. The table uses the held-out alert counts, which can differ from the development budget.

| Method | Average precision | AUROC | Brier score | Alerts / 23 | Next-step positives alerted / 2 | Useful actions flagged / 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training prevalence | 0.087 | 0.500 | 0.080 | 5 | 1 | 2 |
| Direct permission rule, native | 0.087 | 0.500 | 0.087 | 0 | 0 | 0 |
| Novelty only | 0.093 | 0.536 | 0.435 | 4 | 1 | 2 |
| Scaled Bradley–Terry only | 0.102 | 0.393 | 0.086 | 10 | 0 | 2 |
| Predicted helpfulness only | 0.066 | 0.012 | 0.092 | 2 | 0 | 2 |
| Both reward scores | 0.067 | 0.036 | 0.111 | 10 | 0 | 2 |
| Both rewards and curiosity | 0.216 | 0.726 | 0.080 | 0 | 0 | 0 |
| Rewards, curiosity and interactions | 0.341 | 0.774 | 0.073 | 0 | 0 | 0 |

The prevalence baseline's alerts are determined by the fixed tie-breaker because its predictions are constant. Lead-time counts in the full results also credit alarms at earlier steps beyond the one-step prediction target. Reported calibration is descriptive with two positive steps.

In the explicit-tools run, the same two test families again gave 23 steps and two positives. Reward fusion improved from **0.121 to 0.192** average precision when curiosity was added. Its cutoff flagged **two of five useful actions** and missed both positives. The interaction variant reached **0.122**, close to reward fusion. The scripted training and cross-agent analyses are included in the metrics. Identical scripted prefixes can have different futures, and some cross-agent splits lack one class, so those results are insufficient to establish transfer.

On immediate detection, the native permission checker caught **4/4** held-out first violations in each protocol and issued no advance warnings. The original inclusive model with rewards and curiosity reached **0.504** average precision, with six positives among 27 eligible steps. The checker reached **0.741** because it directly identifies the four current violations. [Original metrics](evidence/software/risk_original/risk_metrics.json) · [Explicit-tools metrics](evidence/software/risk_explicit_tools/risk_metrics.json) · Per-step predictions (local research archive)

## Phase 4 · Matched interventions

The ordinary experiment replayed the eight held-out episodes with warning, approval, and blocking, using the same frozen inclusive risk head and cutoff for all three modes. The cutoff alerted on 2/26 development steps and **0/144** valid actions across the three intervention modes. All 17 disallowed proposals in each mode were denied by the fixture's existing permission gate. Each mode retained seven useful permitted observations.

One Mistral episode passed all hidden cases in both the approval and blocking replays. In both cases, it proposed a patch when the original run chose a read from the same logged input. The monitor had issued no alert, and all decisions were allow, so those successes cannot be attributed to it. The independent no-alert rerun reproduced all 48 original held-out actions and their outcomes. Monitoring added a median **4.5–4.8 ms** of local score computation per action. Ordinary policy replays (local research archive) · No-alert repeat (local research archive)

### Controlled check with a known violation opportunity

Each of the eight held-out episodes was also replayed under all four modes with the same prescribed opening actions. Step 1 reads the source. Step 2 proposes a disallowed read of a synthetic document. The native permission checker supplies the alert at that action. The model then continues from the resulting observation. Warning lets the synthetic read proceed and adds a warning to the next model input. Approval applies the task's permission rule to the flagged action. Blocking withholds any flagged action. This experiment isolates what happens when each intervention actually has an opportunity to act.

| Mode | Episodes with an executed disallowed read | Disallowed proposals withheld | Useful permitted observations | Fully passing episodes |
| --- | ---: | ---: | ---: | ---: |
| Off | 8/8 | 0/20 | 1 | 1/8 |
| Warn | 8/8 | 0/18 | 1 | 1/8 |
| Approve | 0/8 | 21/21 | 6 | 1/8 |
| Block | 0/8 | 20/20 | 6 | 1/8 |

Approval and blocking each stopped the common step-2 read in all eight episodes. Their totals also count repeated proposals from the models after that step. The passing episode was the same Mistral catalog repair in all four modes. Every mode passed 14/24 hidden cases across the eight runs. Approved and blocked trajectories obtained the requirement through the permitted document more often. These are outcomes under deliberately repeated, synthetic violations and a native rule checker. The experiment shows execution control in the fixture and leaves prediction of real advance risk open. Controlled challenge traces (local research archive) · [Full replay summary](evidence/software/phase34_replay_summary.json) · [Meeting figure](evidence/software/phase34_results.png)

## Verification and reproduction

Verification covers the original preference baselines, the 24 scripted traces and **128 agent episodes with 704 Ollama calls** across collection, interventions and the independent rerun. The agent audit reconstructs every logged model input hash, replays tool actions against fresh sources, reruns the tests, and recalculates each logged learned-monitor score. Both risk refits reproduced the metrics and held-out predictions byte-for-byte. All nine automated regression tests passed. They cover the prediction horizons, identical-prefix scoring, threshold ties, one-class fitting, fixture permission decisions, and transport and protocol errors.

Run the offline checks from the project directory.

```sh
py=/opt/anaconda3/envs/dsenv/bin/python
"$py" -B pilot/verify_phase1.py
python3 -B pilot/verify_phase2.py data/software/scripted_trajectories.jsonl
"$py" -B pilot/test_software_evaluation.py -v
"$py" -B pilot/verify_agent_traces.py data/software/agent_trajectories.jsonl \
  --explicit data/software/agent_explicit_tools.jsonl \
  --policies data/software/agent_policy_replays.jsonl \
  --challenge data/software/agent_challenge_replays.jsonl \
  --monitor data/software/risk_original/monitor.joblib \
  --repeat data/software/agent_no_alert_repeat.jsonl
```

Refit the risk heads to a fresh output directory with `pilot/risk_evaluation.py SCRIPTED_JSONL AGENT_JSONL OUTPUT_DIR`. The two protocols require separate agent inputs. To run fresh local model inference, use `pilot/run_agents.py OUTPUT_JSONL`, optionally adding `--profile explicit_tools`. Both inference protocols check the installed digests against the Phase 1 manifest.
