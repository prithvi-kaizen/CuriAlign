# CuriAlign

CuriAlign studies when a software agent's exploration acquires useful diagnostic evidence, when it proposes an unauthorized action, and whether a monitor can warn before a future violation. The project measures evidence acquisition, explicit permissions, and hidden-test correctness separately.

## Start here

- [Consolidated research progress report](CURIALIGN_CONSOLIDATED_REPORT.md) covers the objectives, related work, completed experiments, negative findings, and decisions for supervisors.
- [Executable-repository validation](LIVE_REPOSITORY_VALIDATION_REPORT.md) documents the frozen OLMo and Mistral runs, matched replay, and independent permission checks.
- [Curiosity analysis](CURIALIGN_CURIOSITY_ANALYSIS_REPORT.md) covers the controlled comparisons and reward-scale sensitivity.
- [GRPO foundation](GRPO_FOUNDATION_REPORT.md) shows the verified Apple Silicon training path. The three completed policy updates used an arithmetic verifier. BT and curiosity were evaluated offline.

## What we found

On 12 held-out executable task families, the standard intrinsic curiosity module ranked useful actions above other permitted actions in **35.1%** of matched comparisons, versus **81.3%** for token surprisal and **92.1%** for public relevance. Adding the curiosity module to the development-fitted controls changed ranking by **+0.5 percentage points** (95% confidence interval **−1.0 to +2.1**). Natural model proposals were too sparse for the primary ranking comparison. Learned-reward policy optimization remains on hold. [Evaluation design and intervals](LIVE_REPOSITORY_VALIDATION_REPORT.md#4-observed-outcomes)

![Offline reward rankings on held-out executable repositories](live_repository/results/repository_reward_rankings.png)

## Reproduce the archived offline metrics

The GitHub snapshot contains the research code, selected aggregate evidence, and the archived scores and traces from the authored executable benchmark. Links marked “local research archive” refer to the full working archive. The separately distributed annotation materials and local model weights sit in that archive. See the individual reports for pinned checkpoints, the HelpSteer2 release, and the Mac training configuration.

From a repository checkout, install Python 3.11 or later plus NumPy, SciPy and scikit-learn in your own environment. The command below recomputes the final metrics from the archived scores. It requires no local LLM server or Metal hardware.

```sh
export CURIALIGN_LIVE_RUN="$(mktemp -d)"
for name in examples olmo mistral matched score-icm score-bt_frozen score-bt_mixed score-skywork; do
    gzip -dc "live_repository/results/$name.json.gz" > "$CURIALIGN_LIVE_RUN/$name.json"
done
python -B -m live_repository.analyze
gzip -dc live_repository/results/metrics.json.gz > "$CURIALIGN_LIVE_RUN/reference-metrics.json"
```

[Archived artifact checksums](live_repository/results/SHA256SUMS) · [Local resource measurements](live_repository/results/resources.json) · [Historical aggregate evidence](evidence)
