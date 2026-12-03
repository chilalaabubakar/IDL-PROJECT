# Finder selection on the validation defects

Found (%) on real defects, calibrated; mean over runs (seeds). Chosen on validation only.

| Candidate | Runs | Val vac | Val int | Val displ | Val anti | **Val all** | Test all |
|---|---|---|---|---|---|---|---|
| Transformer, 20,000 updates | 3 | 58.0 | 48.5 | 50.0 | 57.0 | 53.7 ± 1.0 | 53.6 |
| CNN, 20,000 updates | 3 | 56.5 | 49.5 | 45.3 | 56.0 | 52.4 ± 0.7 | 54.0 |
| EGNN from denoiser, 60,000 updates | 1 | 56.5 | 48.5 | 47.8 | 54.5 | 52.2 | 54.0 |
| EGNN from denoiser, 20,000 updates | 1 | 58.0 | 47.0 | 46.3 | 50.5 | 50.8 | 50.3 |
| Ablation: real_only, 2,000 updates | 3 | 55.5 | 34.7 | 47.5 | 42.5 | 44.8 ± 0.9 | 43.8 |
| Ablation: reference, 2,000 updates | 3 | 56.2 | 34.3 | 44.3 | 43.0 | 44.5 ± 0.8 | 43.8 |
| EGNN from random weights, 20,000 updates | 3 | 54.3 | 32.2 | 46.3 | 42.7 | 43.6 ± 0.9 | 43.5 |
| Ablation: no_weights, 2,000 updates | 3 | 55.2 | 35.3 | 41.0 | 35.7 | 41.9 ± 1.1 | 42.7 |
| Ablation: scratch, 2,000 updates | 3 | 12.2 | 26.8 | 22.6 | 27.2 | 22.2 ± 3.2 | 21.9 |
| Ablation: layers2, 2,000 updates | 3 | 11.3 | 27.0 | 21.9 | 23.2 | 20.8 ± 3.3 | 20.6 |
| Ablation: layers1, 2,000 updates | 3 | 8.3 | 21.8 | 16.7 | 14.8 | 15.3 ± 2.0 | 15.6 |

Best single model on validation: attention s1; best family: Transformer, 20,000 updates.
