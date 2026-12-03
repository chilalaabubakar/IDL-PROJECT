# Model selection for the finder (validation defects)

```bash
python scripts/pilots/finder_selection.py --out results/finder_selection_20261203   # ~1.5 h, 4 CPU cores
```

Every saved finder is scored on the real defects of the validation split (734: 200 vacancies,
200 interstitials, 200 antisites, 134 displacements) and, for reference only, of the test split
(750). Each finder flags the atom with the highest calibrated probability of the defect's role;
the defect is found when that atom is within 1.5 sigma of a defect site.

Candidates (29 runs, 11 settings):

| Setting | Runs | Weights |
|---|---|---|
| EGNN from the denoiser, 60,000 updates (finder of the earlier reports) | 1 | `results/kaggle_pd_20261110-1042Z/training/pd_detect_v2/ema.pt` |
| EGNN from the denoiser, 20,000 updates | 1 | `results/kaggle_pd_20261107-2024Z/training/pd_detect/ema.pt` |
| EGNN from random weights, transformer, CNN, 20,000 updates | 3 each | `results/kaggle_arch_20261115-*/training/{egnn_scratch,attention,cnn}_s{0,1,2}/ema.pt` |
| Six ablation settings, 2,000 updates | 3 each | `results/point_defects_ablations_20261112/*.pt` (seed 0), `results/point_defects_seeds_20261114/*_s{1,2}.pt` |

Rule: the setting with the highest mean share found on validation, and within it the run with
the highest share. Test numbers are not used to choose.

Files: `selection.json` (every run: share found per type on validation and test, and the
outcome of every defect, in the order of `real_defects`; means and spreads per setting; the
chosen run), `summary.md` (the table), `run.log`.
