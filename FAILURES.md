# Failure modes, fixes, and results

Honest engineering notes for this project. Nothing here is invented for polish.

## What can go wrong

- **Small subset, few seeds.** Ablations use an 8,000 sentence subset and 3 seeds to fit in CPU time. Impact: differences between settings can be noise. Mitigation: results are reported as mean and standard deviation, with significance tests against a TF-IDF baseline.
- **Validation set used as the test set.** The comparison uses SST-2 validation, not the hidden GLUE test set, so numbers are not directly comparable with leaderboard scores.
- **Overlap between training and evaluation text.** Mitigation: a contamination check is included with the expanded evaluation sets.
- **Speed numbers on other hardware.** All latency, throughput and quantisation figures come from one 8 vCPU machine with no GPU. They will differ elsewhere, and there are no GPU or fp16 results.

## What went wrong

1. **Planned runs were dropped.** The 16,000 row size step, a 2e-4 learning rate and a zero weight decay run were planned but cut for time.

## Results

- Every number in the README comes from runs on 24 November 2026 between 15:20 and 17:10 London time, and the result files are committed in `results/`.
- There is no CI workflow yet.
