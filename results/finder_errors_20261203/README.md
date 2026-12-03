# False negatives and false positives of the finder, and its symmetries

```bash
python scripts/pilots/finder_errors.py --out results/finder_errors_20261203/egnn_from_denoiser
python scripts/pilots/finder_errors.py --out results/finder_errors_20261203/transformer_s1 \
    --finder results/kaggle_arch_20261115-0225Z/training/attention_s1/ema.pt
python scripts/pilots/equivariance_check.py --out results/finder_errors_20261203/symmetry.json
python scripts/pilots/equivariance_check.py --out results/finder_errors_20261203/symmetry.json --other-only \
    --other transformer_s1=results/kaggle_arch_20261115-0225Z/training/attention_s1/ema.pt
```

`transformer_s1/` is the finder chosen on validation (`results/finder_selection_20261203/`);
`egnn_from_denoiser/` is the EGNN of the earlier reports (60,000 updates), for comparison.
Real defects of the validation (734) and test (750) splits, calibrated probabilities unless
a key says raw. Each folder holds `errors.json`, `glass_scores.csv` and `run.log`.

`errors.json`, per split:

- `defects`: per defect type, locating with the type given. `found_top1` is the measure of the
  reports; `found_top3`, `found_top5`: any of the 3 or 5 highest-ranked atoms within 1.5 sigma.
  For the misses (false negatives): median distance of the wrong flag from the defect
  (sigma), share of wrong flags among the 10% highest-energy atoms of their glass, and the
  energy rank of the flagged atom. The probability of the flagged atom: medians for found and
  missed defects, the AUC that separates them, and the share found when it is above 0.5.
- `atoms`: every atom of the defected and defect-free glasses, true role against the most
  probable role (5 x 5 confusion matrix, rows true), precision and recall per role, intact
  atoms called defective per glass.
- `glass` (top level): is a glass defective? Score = max over atoms of (1 - P(intact)). Counts
  of false positives (defect-free glasses called defective) and false negatives (defected
  glasses not called defective) at threshold 0.5 and at the threshold that maximises true
  positive rate minus false positive rate on validation, calibrated and raw; AUC; ROC points.

`symmetry.json`: 20 test glasses (5 per type), each of the 8 turns and mirrors of the square
box with a random shift and a random renumbering, in double precision. EGNN finder: largest
change of a role probability; denoiser: largest error of d(gX) - Q d(X) relative to max |d|;
whether the flagged atom stays the same. `other_finders`: the same test for the transformer.
