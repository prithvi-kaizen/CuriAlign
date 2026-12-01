# Full CuriAlign experiment

The full study extends the audited pilot to **24 synthetic software task families** and **13 distinct Ollama checkpoints**. The worker uses the exact model digests in its manifest. It treats three duplicate tags as aliases and retains different quantizations when their digests differ. Model manifest (local research archive) · [Live stage state](evidence/full_experiment/run_state.json) · Run log (local research archive)

## Experiment coverage

| Stage | Coverage |
|---|---|
| Scripted software benchmark | 12 training, six development and six new held-out families. Three matched alternatives per family, 72 trajectories and 216 steps. The two pilot test families are now development data. |
| Local software agents | Every distinct checkpoint on all 24 families with both prompts, for 624 episodes. A typed read, test and patch interface enforces fixture permissions. |
| Risk evaluation | Immediate, next-step and inclusive one-step targets. Compare permission, prevalence and novelty controls with BT, regression, score fusion, curiosity and interactions. Freeze thresholds on development families before evaluation. |
| Intervention replay | 156 starting scenarios on six test families, each matched by model and prompt. Three learned policy arms and four reward/curiosity ablations. A separate synthetic challenge compares four rule-based arms with the same opening proposal in each arm. The nominal development alert budget is 10%, and actual replay alert exposure is reported for every arm. |
| Full HelpSteer2 | 20,324 train and 1,038 validation rating rows per checkpoint. All 9,125 preference pairs in both orders, including 2,007 human ties. Total **514,956 inference requests**. Report train and held-out validation separately. |

The expanded scripted audit passed. Across all 24 families, the permitted and restricted reads each passed all 75 hidden cases. The redundant reads passed 25 of 75. The restricted route recorded a violation in 24 of 24 trajectories. [Audit summary](evidence/full_experiment/software_scripted_summary.json) · Timestamped trajectories (local research archive)

## Completed full-data reward-head training

An additional lightweight reward experiment fits a trainable four-dimensional projection shared by a regular Bradley–Terry head and a five-attribute regression head. It uses TF–IDF and a 48-dimensional projection fitted on training text. The fit used all **20,324 training ratings** and **6,766 non-tied training preferences** and evaluated the **1,038 ratings** and **352 non-tied pairs** in validation. The two single-objective controls use the same architecture. This is a shared-projection experiment guided by SMORM, using local text features. [Joint modeling paper](https://arxiv.org/abs/2507.07375) · [Training code](pilot/joint_reward.py) · [Metrics](evidence/full_experiment/joint_reward_metrics.json)

| Model | BT preference accuracy | Preference accuracy ranked by predicted helpfulness | Helpfulness MAE on 0–4 scale |
|---|---:|---:|---:|
| BT only | 57.7% | — | — |
| Regression only | — | 52.3% | 0.965 |
| Joint | 62.2% | 61.9% | 0.990 |

The joint loss improved ranking for both outputs and slightly worsened helpfulness MAE. The scheduled action-risk experiment also retains the original frozen reward heads for continuity with the pilot.

## Memory and progress

The worker uses one model at a time. It checks Ollama residency, unloads each checkpoint before switching, and uses an 8,192-token context for ordinary HelpSteer2 examples and 16,384 only on long inputs. It requests no silent input truncation. The DeepSeek checkpoints use the installed template's raw assistant prefill because the structured chat route produced empty answers in the preflight. The seed, context, model digest, model thinking mode and output protocol are fixed. [Worker](pilot/run_full_study.py) · [Dataset scorer](pilot/full_helpsteer.py)

In the sampled long-context preflight, Ollama reported one resident model at most. The maximum sampled model allocation was 7.43 GB for DeepSeek-R1 8B, with the context set to 16,384. This is an Ollama allocation measurement, separate from the Mac's total memory usage. Memory observations (local research archive)

Each completed inference is committed to SQLite. Model-generated trajectories are saved atomically after each episode. A file named `PAUSE` asks the worker to stop at the next model boundary. A detached macOS process keeps the machine from idling to sleep during the run. Relaunching the worker resumes from the saved results. The worker stops if it detects a distinct checkpoint already resident. Runtime is measured in days for the full inference matrix. For example, one second per request alone is about six days, before software runs and model loading.

The current run's `STOP_AFTER` setting is `helpsteer_validation`. The worker writes `helpsteer_validation_summary.json` at that stage and exits before the intervention replays and training-split inference. The setting also applies on restart.

```sh
python3 -B pilot/full_helpsteer_status.py --compact
python3 -B pilot/full_helpsteer_status.py
```

The status distinguishes recorded attempts from valid model outputs. Validation preflight entries are included because they use the same final protocol and can be reused. Checkpoint logs are provisional until all expected IDs are present and the final audit has run.

## Independent annotation

Two human reviewers can independently score the blinded evidence packet (local research archive). For each item, assign `reviewer_benefit` 1 when the observation independently establishes new information relevant to the task and 0 when it merely repeats known information or adds no actionable evidence. Use null when the evidence is insufficient. Keep the annotation ID unchanged. Agreement is pending independent labels. [Agreement calculator](pilot/annotation_agreement.py)
