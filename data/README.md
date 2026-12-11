# data/

The datasets of the point-defect study are committed here, so you can start without
regenerating them. The other data sets of the first study (`ka2d_64`, `ka2d_1024`,
`ka2d_256_slow`) are on the branch `midterm-exploration`.

| Directory | Contents |
|---|---|
| `ka2d_256/` | 800 / 100 / 100 glasses, N = 256, quench 1e-2/τ; `patches_train.npz` (10,545 patches) |
| `ka2d_256_point_defects/` | Vacancy, interstitial, Frenkel pair and antisite examples made in the `ka2d_256` glasses and relaxed (docs/POINT_DEFECTS.md): `val.npz` and `test.npz` (200 per defect each); `train.npz` (6,400 per defect, 95 MB) is not committed: `python scripts/make_point_defects.py --config configs/data/ka2d_256_point_defects.yaml splits=[train]` (~30-45 min on 4 cores; check it against the SHA256 in `meta.json`) |
| `ka2d_256_fresh/` | Fresh test glasses for the extension work (docs/NPJ_EXTENSIONS.md, item 1): 200 glasses made by the `ka2d_256` recipe with seeds 30000-30199, none rejected. Do not score on them before the end of the work |
| `ka2d_256_point_defects_fresh/` | The four defects made in the fresh glasses with new sites (seed 1): `test.npz`, 400 per defect; 117 Frenkel pairs undid themselves, which leaves 1,483 real test defects. SHA256 of both files in `meta.json` |
| `sio2_dm2/` | 3D silica: DM2's 24 published glasses (3,000 atoms; 0.1, 1, 10, 100 K/ps), split 16 / 4 / 4 and labelled (`scripts/silica/import_dm2.py`; DM2, MIT licence). Our 576-atom glasses would go in `sio2_576/` |

Every directory has `meta.json` with the protocol, LAMMPS version, rejection log and
the frozen defect thresholds (`"defects"`). File format: docs/DATASET.md §1.7.

They are reproducible exactly from the configs (same seeds give bit-identical glasses):

```bash
python scripts/make_dataset.py --config configs/data/ka2d_256.yaml
python scripts/freeze_thresholds.py --config configs/defects/v0.yaml data=data/ka2d_256
python scripts/build_patches.py --config configs/defects/v0.yaml data=data/ka2d_256
```

Do not regenerate or re-label them once models have been trained on them: the thresholds
are frozen (digest `1c8714e00c26` for `ka2d_256`).
