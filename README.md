# CuriAlign

CuriAlign studies when software agents find useful diagnostic evidence, when they propose actions outside their permissions, and whether a monitor can warn before a violation. We record what evidence an agent finds and whether its actions are permitted. Hidden tests measure whether its repair works.

## Start here

- The [consolidated research progress report](CURIALIGN_CONSOLIDATED_REPORT.md) brings together the research questions, related work, completed experiments, negative findings, and decisions for supervisors.
- The [executable-repository validation report](LIVE_REPOSITORY_VALIDATION_REPORT.md) describes the frozen OLMo and Mistral runs, how we replayed matched actions, and how we checked permissions independently.
- The [curiosity analysis](CURIALIGN_CURIOSITY_ANALYSIS_REPORT.md) compares reward signals under controlled conditions and shows how the rankings change as reward scales vary.
- The [GRPO foundation report](GRPO_FOUNDATION_REPORT.md) describes the training setup we verified on Apple Silicon. We ran three policy updates using an arithmetic verifier and evaluated BT and curiosity offline.

## What we found

Across 12 held-out executable task families, the standard intrinsic curiosity module ranked useful actions above other permitted actions in **35.1%** of matched comparisons. Token surprisal did so in **81.3%** of comparisons and public relevance in **92.1%**. Adding the curiosity module to controls fitted on development data changed that ranking rate by **+0.5 percentage points** (95% confidence interval **−1.0 to +2.1**). [Evaluation design and intervals](LIVE_REPOSITORY_VALIDATION_REPORT.md#4-observed-outcomes)

The models proposed too few actions on their own to support the primary ranking comparison. Policy optimization with learned rewards remains on hold.

![Offline reward rankings on held-out executable repositories](live_repository/results/repository_reward_rankings.png)

## Reproduce the archived offline metrics

This repository contains the research code, selected summary results, and archived scores and traces from the executable benchmark we built. Links marked “local research archive” refer to the full working archive, which also holds the separately distributed annotation materials and local model weights. The reports list the pinned checkpoints, HelpSteer2 release, and Mac training configuration.

Set up an environment with Python 3.11 or later, NumPy, SciPy and scikit-learn. Run these commands from the repository root to recompute the final metrics from the archived scores. You can do this without a local LLM server or Metal hardware.

```sh
export CURIALIGN_LIVE_RUN="$(mktemp -d)"
for name in examples olmo mistral matched score-icm score-bt_frozen score-bt_mixed score-skywork; do
    gzip -dc "live_repository/results/$name.json.gz" > "$CURIALIGN_LIVE_RUN/$name.json"
done
python -B -m live_repository.analyze
gzip -dc live_repository/results/metrics.json.gz > "$CURIALIGN_LIVE_RUN/reference-metrics.json"
```

[Archived artifact checksums](live_repository/results/SHA256SUMS) · [Local resource measurements](live_repository/results/resources.json) · [Historical aggregate evidence](evidence)
