# Prof. Dabo's recommendations and the new study

On 6 November 2026 we discussed the project with Prof. Ismaila Dabo (Materials Science and
Engineering, Carnegie Mellon University). He raised ten points about the midterm report and
the first version of the study. This branch (`main`, developed as `dabo-point-defects`) holds
the study we did in response. The technical description is in [POINT_DEFECTS.md](POINT_DEFECTS.md).
The first results are in
[results/point_defects_20261107/](../results/point_defects_20261107/README.md).

## The first version in one paragraph

We trained a diffusion model (a periodic EGNN with DM2's training loss) to rebuild a small
region of a 2D Kob-Andersen glass with a requested "defect" at its centre. The defects were
D1− and D1+ (A atoms with at most 5 or at least 8 neighbours) and D2 (a B atom with at least
two B neighbours). On top of that we added held atoms, defect labels, classifier-free
guidance, two tasks, three architectures, several baselines, a generalisation study and a
3D silica plan.

## His points, our answers and what changes

| # | Point raised | Our answer | What changes |
|---|---|---|---|
| 1 | Which models are used at each stage, and why? | Glasses: LAMMPS molecular dynamics (Kob-Andersen potential). Defect labels: hand-written rules. Generator: the EGNN, because its output must respect the periodic box and turn with the glass. MPNN and flat MLP: a symmetry ablation only. Relaxation and checks: FIRE minimisation. 3D: NequIP. For most stages the honest reason was "DM2 did it" or "an ablation". | One model family (the EGNN) and one loss, each with a stated reason. No ablation models in the main story. |
| 2 | The sections are not connected and the text reads as machine-written. | Agreed. Experiments were added one after another and never tied back to one question; terms were explained in plain words next to dense numbers. | The final report is written by the team around one question: problem → method → test → result. |
| 3 | There are methodological and conceptual inconsistencies. | Agreed. Some of them are listed below the table. | The new study uses one dataset, one model setting, one success test and one denominator throughout. |
| 4 | The minimum viable study is already in the training section; the work is overdone. | Agreed. The training section, a network that learns to remove a perturbation from a glass, is the study. | The new study is that training section with a physical perturbation (a defect) in place of random noise. |
| 5 | What do the equations actually model? | See "What the equations model" below. The report never said. | The report explains each equation physically, with evidence. |
| 6 | Try reconstructing the original structure from its defected counterpart. | Adopted: the **repair** task. | Main task 1. |
| 7 | Or learn to identify incorrect structures. | Adopted: the **finding** task. | Main task 2. |
| 8 | The defect types look arbitrary and follow no concept in computational materials science. | Agreed. The thresholds were chosen so each defect covered 1-5% of atoms; a Voronoi definition was dropped because it was "too rare". | Standard point defects: vacancy, interstitial, Frenkel pair, antisite. For silica: the oxygen vacancy (E′ precursor), 3- and 5-fold Si, non-bridging O, 3-fold O. |
| 9 | Why use AI to generate defects when they can be made without it? | Agreed. In our 2D glass, one melt-quench takes 2.9 s and holds about 10 D2 sites, and hand insertion works 30% of the time. | We no longer generate defects. We find and repair them. A learned model can do both without an interatomic potential; the simulation supplies the ground truth to check it. |
| 10 | The method is too complex and still inconsistent. | Agreed. | Removed from the new study: defect labels, guidance, held atoms, Task A, the symmetry ladder, hand insertion and the generalisation sweep. Kept: one model, one loss, and physical baselines (minimisation, per-atom energy). |

### Inconsistencies in the first version (point 3)

- The report said "we keep DM2's training target and sampler", but we changed the noise range,
  added a noise-level input and cut the sampler from 2,900 to 100 steps.
- Different trained models served different defects (noise range 1.0 for D2, 0.5 for D1−).
- The chance baseline used 2,900 sampling steps, the model 100.
- The model rebuilt about 58 atoms (a 4σ region); hand insertion pasted a 1.5σ patch.
- Three guidance settings (w = 2, 6 and per model) fed one headline number ("1.5-2.4 times").
- The realism measure mixed successes and failures in one table and used successes only in
  another.
- Some requested sites were already defects before editing. They were counted in the main
  table and excluded in the generalisation study.
- The motivation said molecular dynamics is slow, but our own data showed a glass takes 2.9 s.

### What the equations model (point 5)

- **Input features.** These are bookkeeping: how atom type, held flag, label and noise level
  become numbers.
- **EGNN layer.** Each output arrow is a sum over neighbours of (neighbour vector × learned
  weight). That is the form of a pair force, F_i = Σ_j r_ij f(r_ij), with weights that depend
  on the local environment. The network is a learned many-body force field.
- **Training loss.** For noisy positions x = x0 + σε, the network d(x, σ) is trained to
  predict the shift x − x0. The best possible answer is d = −σ² ∇ log p_σ(x) (Tweedie's
  formula), so the correction −d points towards more probable glass structures. This is a
  learned restoring force. On our test glasses its direction agrees with the physical
  Kob-Andersen force (cosine 0.81 at σ = 0.05), more closely than the straight line back to
  the original does (0.68).
- **Sampler.** Repeated noisy steps down this learned landscape, with shrinking noise, amount
  to a simulated quench with learned forces. That is why the number of steps behaved like a
  cooling rate.
- **Classifier-free guidance.** It samples from p(x) p(label | x)^(1+w), tilting towards
  structures a hidden classifier finds more defect-like. Larger w gave more successes but
  less natural surroundings, the trade-off seen between w = 2 and w = 6.

## The new study

**Question.** Given a relaxed glass that contains a standard point defect, can a denoising
diffusion model **find** the defect and **repair** it, that is, give back the defect-free
glass it came from?

**Defects.** Each defect is made by a known operation on a known glass, so the original is
the exact target and no detection thresholds are needed:

- vacancy (remove an atom);
- interstitial (add a small atom in a gap);
- Frenkel pair (move an atom 1.2-3σ into a gap);
- antisite (swap an A atom and its nearest B atom).

The defected glass is then minimised with all atoms free.

**Models.** One EGNN, two uses:

- **Repair:** DM2's loss with a defect, not only noise, to remove.
- **Finding:** the same network with a per-atom head over five roles (intact, next to an
  empty site, extra atom, displaced atom, wrong species).

**Baselines.**

- **Repair:** energy minimisation, with and without a random shake.
- **Finding:** the per-atom energy, which needs the potential.

**First results, before any training** (the existing denoiser, never shown a defect; 200 test
defects each):

| Defect | Found by the denoiser (no potential) | Found by the energy (needs the potential) | Original glass restored |
|---|---|---|---|
| Vacancy | **44%** | 29.5% | **41-43.5%** vs 26% with the energy |
| Interstitial | 12% | **28%** | 6% vs **21%** with the energy |
| Frenkel pair | 19% | 28.5% | **8%** vs 0.5% by shaking alone |
| Antisite | 15% | **29%** | 0% vs 4% with the energy |

The untrained denoiser already finds vacancies better than the energy does. It does not know
how to undo the other defects. That is why both models were then trained on the defects.

**After the first training** (`results/point_defects_trained_20261107/`), the trained finder
locates the defect more often than the potential's energies for three of the four types:

| Defect | Found: trained finder | Found: energy | Restored with the trained models | Restored via energy |
|---|---|---|---|---|
| Vacancy | **66%** | 29.5% | **51-54%** | 26% |
| Interstitial | **46.5%** | 28% | **34.5-35%** | 21% |
| Antisite | **44.5%** | 29% | **27%** | 13.5% |
| Frenkel pair | 26% | 28.5% | 10% (region given) | 0.5% |

Almost all of the gain came from the finder. The repair model learned to remove noise but
not the defect, because the defect atoms were a tiny part of its loss. Version 2 of the
repair model fixes this (`notebooks/kaggle_point_defects_v2.ipynb`).

**After repair version 2** (`results/point_defects_v2_20261109/`):

- **Training:** the repair model now learns the defect.
- **With minimisation:** it adds nothing, because once the finder fixes the atom count or
  species, minimisation does the rest.
- **Without a potential:** it often leaves overlapping atoms.
- **Answers to points 6 and 7:** a learned finder that needs no potential (point 7), plus
  fixing the count or species and minimising (point 6). Given the true location,
  minimisation restores 53-80% of glasses, so better finding is the way forward.

**Improving the finder** (`results/point_defects_finder_20261109/`,
`results/point_defects_finder_v2_20261110/`). Calibrating its probabilities cuts false alarms
on defect-free glasses from 59% to 1%. A longer training run then adds 3.6 points of finding
over all defects (paired p < 0.001), after which it levels off. The finder reported from here
on finds 69.5, 50, 49 and 37% of vacancies, interstitials, antisites and Frenkel pairs (the
energy: 28-29.5%) and restores 53.5, 38, 30 and 18% of the glasses.

**The physics recheck and the report** (`results/point_defects_recheck_20261111/`,
`paper/point_defects_report.pdf`). Checking the physics for the report changed three things:

- **A quarter of the Frenkel pairs were no defects.** The moved atom took the place of a
  neighbour of its own species, which filled the empty site: the original glass again. They
  are left out of every test now (150 real pairs remain). The Frenkel numbers above included
  them.
- **A fair comparison without learning.** Two structural measures that need no potential
  were added as baselines: the size of an atom's cell (free volume) and its number of unlike
  neighbours (chemical order, the natural signature of an antisite).
- **Error bars over glasses** and paired tests against every baseline.

Final numbers on the 750 real test defects (vacancy, interstitial, antisite, Frenkel pair):
the finder finds 69.5, 50, 49 and 45.3%; the best measure without learning 47.5, 28, 31.5 and
32.7%. Restored: 53.5, 38, 30 and 12.7% against 40.5, 21.5, 8 and 7.3%. The finder's lead is
significant everywhere except for restoring Frenkel pairs.

## Plan

| Step | What | Where | Suggested owner |
|---|---|---|---|
| 1 | Train the repair and finding models; evaluate them against the baseline above. Done: the finder works, the repair model needed a fix | `notebooks/kaggle_point_defects.ipynb` | Abubakar Chilala |
| 1b | Retrain the repair model (version 2) and evaluate it, including Frenkel pairs found and repaired with nothing given. Done: the finder carries the result; the repair model adds nothing after minimisation and breaks structures without it | `notebooks/kaggle_point_defects_v2.ipynb` | Abubakar Chilala |
| 1c | Improve finding. Done, no retraining: calibration cuts false alarms on defect-free glasses from 59% to 1% and adds 1-4 points of finding; Frenkel pairs stay hard (`results/point_defects_finder_20261109/`) | `scripts/eval_point_defects.py --calibrate` | Abubakar Chilala, Stacy Cheruto |
| 1d | A longer finder run. Done: finding up 3.6 points over all defects (69.5, 50, 49, 37%; paired p < 0.001), restored within noise; the finder has levelled off (`results/point_defects_finder_v2_20261110/`) | `notebooks/kaggle_point_defects_finder.ipynb` | Abubakar Chilala |
| 1e | Ablations of the finder, one setting per run, 2,000 updates each, three seeds per setting (1f). Done: starting from the denoiser doubles the defects found at equal training (21.9% → 43.8%); one layer is too short a reach; class weights change the labels but not the ranking; training without the annihilated Frenkel pairs makes no difference (`results/point_defects_ablations_20261112/`, `results/point_defects_seeds_20261114/`) | `scripts/pilots/finder_ablations.sh`, `scripts/pilots/finder_ablations.py` | Abubakar Chilala |
| 1f | Stability of the EGNN (his remark that EGNNs can be unstable): every update logged, the six 2,000-update ablation runs with three seeds. Done: no run diverged; spikes from the denoiser start, contained by clipping; the finder varies by 0.8 points between seeds; the ablation table holds (`results/point_defects_seeds_20261114/`) | `scripts/pilots/finder_seeds.sh`, `scripts/pilots/finder_seeds.py` | Abubakar Chilala |
| 1g | Other finders against the EGNN, from random weights, three seeds each. Done: the transformer finds 53.6% and the CNN 54.0%, against 43.5% for the EGNN trained the same way; neither has gradient spikes; they match the report's finder (54.0%) with a third of its training; the CNN is not exactly shift-invariant (`results/point_defects_architectures_20261115/`). In the report: Sections 5.5 and 5.6 | `notebooks/kaggle_attention_finder.ipynb`, `notebooks/kaggle_cnn_finder.ipynb` | Abubakar Chilala |
| 1h | Let the finder name the type of defect; try the transformer with a denoising start; repeat the repair with the transformer and the CNN as finders. Not started; needs a GPU | `configs/train/` | Abubakar Chilala |
| 2 | Check the defect operations and the success tests; add error bars over glasses. Done: a quarter of the Frenkel pairs had annihilated and are now left out; intervals resample glasses; every comparison is paired (`results/point_defects_recheck_20261111/`) | `scripts/pilots/recheck_real_defects.sh`, `scripts/pilots/point_defect_physics.py` | Stacy Cheruto |
| 3 | Repair procedure: number of denoising steps and starting noise | `scripts/eval_point_defects.py` | Gentille Uwera |
| 4 | Physics checks: training-data generation, minimiser agreement, stability of repaired glasses in molecular dynamics | `scripts/make_point_defects.py`, `glassdiff.md` | Nicholaus Ladislaus |
| 5 | Baselines and the final report, written by the team around the one question. Baselines done (cell size, unlike neighbours, atom energy; local pressure, the probe of Laakkonen & Nieminen 1988 for interstitials, checked for finding: 19% of interstitials, 8.5-16% of the other types). The literature was checked: inserted vacancies and interstitials were identified in a one-species glass in 1988, so the report claims a *learned* finder scored on unseen defects in a two-species glass, not the first identification. Review fixes applied: Holm correction (no conclusion changes), vacancies split by removed species, Frenkel pairs reclassified by site occupancy (66 of 150 are pairs), and the disclosures listed in `docs/POINT_DEFECTS.md`. The report on the 2D study is drafted (`paper/point_defects_report.pdf`); the team should read it, correct it and confirm the contributions table | `paper/`, `scripts/pilots/baseline_routes.py` | Michel Sangwa |
| 6 | The same study in amorphous silica with its standard defects. Stage 1 done: given the site, minimisation restores 76-96% of glasses, but the standard coordination analysis finds only 11-29% of defects (restored 1.5-52.5%); the energy needs the potential and is strong for two defects only (`results/silica_point_defects_20261110-1342Z/`). Stage 2, a learned 3D finder, is justified and not started | `notebooks/kaggle_silica_point_defects.ipynb`, `notebooks/colab_silica_point_defects.ipynb`, `docs/SILICA_POINT_DEFECTS.md` | team |

The owners follow the roles in the midterm report; the team should confirm them.

## Questions to take back to Prof. Dabo

1. Is "the exact original energy minimum" the right measure of repair? In a glass many nearby
   minima are equally natural. The alternative is any defect-free minimum close in energy and
   structure.
2. For the main result, should we stay with the 2D model glass (cheap, exact ground truth) or
   move to amorphous silica (materials relevance, costlier)?
3. In silica, which defects matter most to him: oxygen vacancies and E′ centres,
   non-bridging oxygens, or over-coordinated Si?
4. Is a model that finds and repairs defects without an interatomic potential the right
   answer to "why AI"? Would structures from experiment (for example microscopy of 2D
   glasses) be the setting to aim for?
5. Our silica potential (fixed charges, the one DM2's glasses were made with) cannot form the
   Si-Si bond of the oxygen vacancy: the two Si push apart instead. Is that acceptable for a
   structural study, or should the vacancies be relaxed with a reactive or machine-learned
   potential, or with DFT for a subset?

## Where the first version lives

The first version (placing D1−, D1+ and D2) is on the branch `midterm-exploration` with its results, the
midterm report, the workshop paper and the generalisation study. This branch holds the new
study only, plus the code and data the two share (see the README). The files of the first
version are not on this branch.
