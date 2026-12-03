# Response to the review of the point-defect report

This answers the review "Fix spec — point-defects report and code" (received 1 December 2026).
We followed its governing principle: for every point we first read what the code does, then
decided whether the code, the writing or a past decision is wrong. Every answer below cites the
file and line we read. Nothing here was taken from memory or from the review itself.

The section, table and appendix numbers in the review ("Reproduction evidence", the appendix
of details, Tables 5-7) belong to the long report, `paper/point_defects_report.tex`. The final
course report, `paper/final_report.tex`, shares most of that text, so every text fix applies to
both.

Status words: **done** (changed and checked), **confirmed** (the review is right; the fix is
planned), **planned**, **not a defect** (checked, nothing to fix), **already done**,
**decision** (needs retraining or new data; not done in this pass), **recorded**.

## 1. Where the code, not the writing, was wrong

The review asks for these first.

1. **Parameters that are never trained (Q1, Q2; A8, B4).** One backward pass through each
   model shows which parameters receive no gradient:

   | Model | Reported | No gradient | Trained |
   |---|---|---|---|
   | Denoiser (and repair network, same design) | 530,696 | 49,793: the last layer's φ_h, gate g and LN | 480,903 |
   | Finder | 523,021 | 66,564: φ_x of all four layers | 456,457 |

   In the denoiser only the vector output is used, and the last layer's update of h feeds
   nothing (`src/glassdiff/models/egnn_pbc.py:90`, `_, out = self.trunk(...)`). In the finder
   the vector output is computed and discarded (`egnn_pbc.py:121`, `h, _ = self.trunk(...)`).
   Outputs are not affected, but the reported counts overstate what is trained, and the
   finder's last layer starts from random rather than pretrained update weights. The review
   framed B4 as "if v^l reads h^l"; in fact v^l reads m^l, which reads h^(l-1)
   (`egnn_pbc.py:46-49`), yet the consequence it anticipated holds.

2. **Frenkel pairs that undid themselves are trained on with defect labels (Q3; B1, C4).** A
   Frenkel pair is kept as valid when the moved atom did not return to within 0.3σ of its own
   site (`src/glassdiff/data/point_defects.py:254`). Pairs that undid themselves by exchange
   (the moved atom takes a neighbour's site, the neighbour fills the hole) pass this test. They
   are removed at evaluation (`already_original`, `point_defects.py:440`) but not in training.
   Count: **1,735 of 6,377 training Frenkel examples (27.2%)**; 50 of 200 test (25.0%) and 65 of
   199 validation (32.7%). In those glasses, atoms of a defect-free structure are taught as
   "displaced" and "next to an empty site". The ablation trained without them (2,000 updates,
   three seeds) found the same share of test defects, 43.8% ± 2.1 against 43.8% ± 0.8, so the
   effect on the reported numbers looks small, but the labels are wrong at the source.

3. **Class weights leave out the defect-free batches (Q9; B3).** The weights are counted over
   the defected training glasses only (`scripts/train_point_defects.py:224-229`), while one
   batch in five is defect-free. They are therefore not the frequencies of the training mix.

4. **Open points ignore the size of the atoms, and the repair search is wider than
   generation (Q4, Q7; A4).** "The most open point" is the grid point farthest from any atom
   in plain distance (`point_defects.py:100-116`); the same routine places atoms when the
   defects are made. The Frenkel repair tries up to eight points 1-3.2σ away
   (`scripts/eval_point_defects.py:321`); generation moved the atom 1.2-3σ. No record says why
   the ranges differ.

5. **Per-glass scores were not saved (Q10; A5).** Only the pooled area under the ROC curve was
   kept. Now fixed; see A5.

**Numbers our recomputation contradicted.** None. The review says four layers of 2.5σ reach
about 95% of the box. Counting, on 200 glasses, the atoms whose messages can reach a given atom
through the neighbour graph gives 8.8%, 29.8%, 64.2% and 94.8% after one to four layers
(`results/review_checks_20261201/receptive_field.json`), which confirms it. An earlier version
of this response gave 99.8% from the area of a 10σ disc; that is only an upper bound, because
messages travel along the edges of the graph, not in straight lines.

## 2. Answers to the review's questions

| Q | Question | Answer | Evidence |
|---|---|---|---|
| Q1 | Does v^l take h^l or h^(l+1)? | Neither: v^l = Σ_j r_ij φ_x(m_ij^l) f_c, and m_ij^l is made from h^(l-1). | `egnn_pbc.py:46-49` |
| Q2 | Does φ_x get gradient in the finder? | No (66,564 parameters). | `egnn_pbc.py:121`; backward pass |
| Q3 | Frenkel truth: occupancy or return to own site? | Return to own site (0.3σ). | `point_defects.py:254` |
| Q4 | Which tessellation? | Open points: none, a 0.05σ grid and plain distance. Cell size: unweighted Voronoi with 3×3 periodic images. Site occupancy: nearest original atom (unweighted Voronoi). | `point_defects.py:100-116`; `scripts/pilots/baseline_routes.py` `voronoi_area`; `point_defects.py:468` |
| Q5 | Rule for "next to an empty site"? | Atoms within 1.4σ_αβ of the removed atom in the original glass. | `point_defects.py:119` `first_shell`, factor 1.4 |
| Q6 | Tie-break between two roles? | In a Frenkel pair the displaced role overwrites "next to an empty site"; no other overlap can occur. | `point_defects.py:250-251` |
| Q7 | How are the eight open points chosen? | Grid points 1-3.2σ from the flagged atom, most open first, at least 0.6σ apart. | `point_defects.py:130`; `eval_point_defects.py:321` |
| Q8 | Does repair read the missing species from the truth? | Yes, and the atom index too. But every glass has exactly 166 A and 90 B atoms, so counting the atoms gives the same species every time, and the restored test ignores atom order. | `eval_point_defects.py:262-263`; `baseline_routes.py:153`; counted on all glasses |
| Q9 | Class-weight frequencies over what? | Defected training glasses only. | `train_point_defects.py:224-229` |
| Q10 | Per-glass scores saved? | No (now yes). | `eval_point_defects.py` `glass_level` |
| Q11 | Frenkel credit and flag? | Credit if the flagged atom is within 1.5σ of either end; the flag is the highest "displaced atom" probability. | `eval_point_defects.py:207`, `214-217` |

## 3. Response to each issue

### Tier A (evaluation only)

- **A1 species at repair: not a defect for the numbers.** Because the composition is fixed
  (166 A, 90 B in every glass), inferring the missing species by counting gives the same answer
  in every case, so no restored rate can change. We will state in the text that the repair is
  given the defect type, and that for a vacancy the missing species follows from counting atoms.
  The code change is optional.
- **A2 minimiser tolerance: done, no effect.** `scripts/pilots/review_checks.py tolerance`
  reran the restored test with the repair minimiser stopped at a largest force of 1e-8 instead
  of 1e-6, everything else unchanged, on the first 50 test examples of each type (187 real
  defects: 50 vacancies, 50 interstitials, 37 Frenkel pairs, 50 antisites), for every repair
  route of the finder and of the classical measures. **None of the 935 restored verdicts
  changed**, and all 1,231 minimisations reached 1e-8 (`results/review_checks_20261201/tolerance.json`).
  In this run the classical measures' reference statistics came from the 25 glasses of the
  subset rather than the whole test split, so their flags, and with them their rates, differ
  from the report; both tolerances used the same flags, so the comparison holds. The script now
  uses the whole test split and reproduces the report's flags defect by defect (checked on the
  first 50 vacancies and interstitials); `notebooks/kaggle_review_checks.ipynb` runs the
  corrected check, for all 750 defects with `TOLERANCE_EXAMPLES = 200`.
- **A3 Frenkel scoring and credit: planned.** We will rescore from the saved model outputs with
  credit restricted to the displaced end, and report it next to the current rule. Vacancy,
  interstitial and antisite rates cannot change.
- **A4 open points: confirmed, deferred.** A repair-only change would change the restored rates.
  We will describe the plain-distance rule and the 1-3.2σ range in the text and leave the change
  for a later pass, because the generation call uses the same routine (Tier B).
- **A5 per-type AUC: done.** `scripts/pilots/review_checks.py glass-auc`,
  `results/review_checks_20261201/glass_auc.json`, per-glass scores in `glass_scores.csv`. The
  pooled value is reproduced exactly (0.752 calibrated, 0.753 raw).

  | Defect type | AUC (calibrated) | 95% interval | Atom count alone |
  |---|---|---|---|
  | Vacancy | 0.855 | 0.815-0.892 | 1.0 (255 atoms) |
  | Interstitial | 0.661 | 0.611-0.710 | 1.0 (257 atoms) |
  | Frenkel pair | 0.769 | 0.716-0.819 | 0.5 (256 atoms) |
  | Antisite | 0.725 | 0.672-0.775 | 0.5 (256 atoms) |
  | Pooled | 0.752 | | |

  The finder does not count atoms; counting alone would separate vacancy and interstitial
  glasses perfectly. Intervals: 10,000 bootstrap resamples of the 100 test glasses.
- **A6 cosine across noise levels: planned.** Denoiser inference only; the report's 0.81 is at
  σ_n = 0.05 alone.
- **A7 multiple comparisons: already done.** Holm's correction over the 12 comparisons of each
  family (finder against three measures, four types) is implemented
  (`paper/make_report_numbers.py` `holm`) and reported. The leads survive: for vacancies,
  interstitials and antisites p < 0.001 against every measure after correction; for Frenkel
  pairs p = 0.002, < 0.001 and 0.014 against cell size, unlike neighbours and atom energy.
- **A8 parameter counts: confirmed** (section 1). We will report trained-parameter counts per
  model. No code change is needed; outputs stay the same.

### Tier B (would need retraining; not done)

| | What it would change | Recommendation |
|---|---|---|
| B1 Frenkel truth by occupancy | All Frenkel labels, the finder's training set, every Frenkel number | Report as a limitation now (27.2% of training pairs); fix if the study is extended |
| B2 role definitions by tessellation | All role labels, class weights, the finder | Report the current rule (1.4σ_αβ shell) in the text |
| B3 class weights over the training mix | Finder training | Report as a limitation |
| B4 last-layer update untrained in the denoiser | All three models | A design consequence of using only the vector output; report it with A8 |

No Tier B patch has been written or merged, so the repository and the reported numbers still
agree.

### Tier C (the writing)

| | Status |
|---|---|
| C1 layer index on m, h and the functions in Eq. 3 | **Done** in the final report (commit 048a5d7); long report planned |
| C2 symmetry wording: the network is invariant to shifts and local rotations; the square box keeps eight symmetries (quarter turns and mirrors) | Planned |
| C3 receptive field: the share of the glass an atom's label can depend on is 9%, 30%, 64% and 95% after one to four layers | **Done** in the draft (`paper/idl_project_v3.tex`) |
| C4 wider Frenkel caveat: mislabelled atoms belong to the shared intact class | Planned, with the 27.2% count |
| C5 single-run statement for the main finder; ±7-point intervals are test-sample noise only; 20,000 → 60,000 is one trajectory | Planned |
| C6 repair v1 → v2 changed the weighting and the noise schedule together | Planned |
| C7 the energy route's lowest-energy rule and the 11% of antisites and 9% of Frenkel pairs whose defected glass is lower in energy | Planned |
| C8 "Reproduction evidence" renamed "Consistency checks", saying what they do and do not establish | Planned |
| C9 the five roles with their counts | **Checked**: 98.455% intact; per glass of the type, 5.91 (vacancy) and 5.92 (Frenkel) atoms next to an empty site, 1 extra atom, 1 displaced atom, 2 wrong-species atoms. These give weights 1, 9.23, 31.74, 31.79, 22.44, as reported (1, 9.2, 31.7, 31.8, 22.4). Text planned |
| C10 move method content out of the appendix | Planned after C9, A1 and A4 |

### Tier D (recorded, no action)

More seeds; a combined baseline over the three measures (they correlate at −0.90 and −0.84); a
layer-count ablation beyond 1, 2 and 4 layers.

## 4. Ledger

| ID | Tier | Status | Evidence |
|---|---|---|---|
| Q1-Q11 | | answered | section 2 |
| A1 | A | not a defect (numbers); text planned | Q8; composition 166/90 in every glass |
| A2 | A | done: 0 of 935 verdicts changed | `results/review_checks_20261201/tolerance.json` |
| A3 | A | planned | |
| A4 | A | confirmed, deferred | Q4, Q7 |
| A5 | A | done | `results/review_checks_20261201/` |
| A6 | A | planned | |
| A7 | A | already done | `make_report_numbers.py` `holm` |
| A8 | A | confirmed; text planned | backward pass, section 1 |
| B1 | B | decision | 1,735 of 6,377 training pairs |
| B2 | B | decision | Q5, Q6 |
| B3 | B | decision | Q9 |
| B4 | B | decision | Q1, section 1 |
| C1 | C | done (final report) | commit 048a5d7 |
| C2-C10 | C | planned | |
| D | D | recorded | |
