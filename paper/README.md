# The reports

`final_report.tex` / `final_report.pdf`: **the final course report** (11-785), organised by the
course rubric: overview, related work, methodology, baselines and extensions, results and
analysis, discussion, future directions, conclusions, contributions. Its model description
table (`fr_table_models.tex`) follows the layout of Table 1 of Henderson et al., Nucleic
Acids Research 2019. Appendix A answers the TA reviews of the midterm report, with numbers from
the midterm study on the branch `main`. It uses the numbers and tables of the long report below
and adds:

```bash
python scripts/pilots/final_report_analysis.py shapes        # output shapes, parameter counts
python scripts/pilots/final_report_analysis.py splits        # training / validation / test
python scripts/pilots/final_report_analysis.py features      # learned features (t-SNE)
python scripts/pilots/final_report_analysis.py sensitivity   # shaken inputs (~25 min)
python paper/make_final_numbers.py                           # fr_numbers.tex, fr_table_*.tex
python paper/make_final_figures.py                           # figures/fr_fig_*
cd paper && latexmk -pdf -outdir=build final_report.tex && cp build/final_report.pdf .
```

`final_report_no_credits.pdf` is the same report without the Contributions table

```bash
cd paper && latexmk -pdf -outdir=build -jobname=final_report_no_credits \
    -pdflatex='pdflatex %O "\def\nocredits{}\input{%S}"' final_report.tex
cp build/final_report_no_credits.pdf .
```

`idl_project_v5.tex` / `idl_project_v5.pdf`: **the final course report, revised after the
review of the v4 draft** (`idl_project_v3.tex`). Finding only: the repair of defects is left
out. It explains why the EGNN layer is equivariant (following Satorras et al. 2021) with one
notation for all equations, chooses the finder on validation among 29 trained candidates, and
counts its false negatives and false positives. It adds to the numbers above:

```bash
python scripts/pilots/finder_selection.py --out results/finder_selection_20261203   # ~1.5 h
python scripts/pilots/finder_errors.py --out results/finder_errors_20261203/transformer_s1 \
    --finder results/kaggle_arch_20261115-0225Z/training/attention_s1/ema.pt         # ~5 min
python scripts/pilots/finder_errors.py --out results/finder_errors_20261203/egnn_from_denoiser
python scripts/pilots/equivariance_check.py --out results/finder_errors_20261203/symmetry.json
python paper/make_v5_numbers.py    # v5_numbers.tex, v5_table_found/selection/errors.tex
python paper/make_v5_figures.py    # figures/v5_fig_network, figures/v5_fig_errors
cd paper && latexmk -pdf -outdir=build idl_project_v5.tex && cp build/idl_project_v5.pdf .
```

`v5_table_models.tex` is `fr_table_models.tex` without the repair network. The no-credits
variant is built as for the final report, with `-jobname=idl_project_v5_no_credits`. The report
points readers to the tag `final-report-v5`, to be set on the commit that holds this version.

The main text (title to Conclusions) fits in 10 pages, as the course rubric asks; Contributions,
Code and data and References follow on pages 11 to 13. To fit, it leaves out the answer to the
midterm reviews (Appendix A of `final_report.tex`), the shapes and splits tables (the split
results are given in the text) and the figures of the defects, the baselines and the learned
features. Those remain in `final_report.tex`.

`npj_manuscript.tex` / `npj_manuscript.pdf` and `npj_supplementary.tex` /
`npj_supplementary.pdf`: **the journal manuscript** for npj Computational Materials (Article:
abstract, introduction, results, discussion, methods; four figures and two tables in the main
text) and its Supplementary Information. It uses the numbers of the two reports above and
below, plus the tables and numbers written by `make_manuscript_tables.py` (`ms_*.tex`). Build
the supplementary file first, because the manuscript cites its table and figure numbers:

```bash
python paper/make_manuscript_tables.py   # ms_numbers.tex, ms_table_*.tex, ms_si_*.tex
cd paper && latexmk -pdf -outdir=build npj_supplementary.tex npj_manuscript.tex
cp build/npj_supplementary.pdf build/npj_manuscript.pdf .
```

`point_defects_report.tex` / `point_defects_report.pdf`: **the report on the two-dimensional
point-defect study** (finding and repairing vacancies, interstitials, Frenkel pairs and
antisites), written after Prof. Dabo's review. Every number in it is read from
`results/point_defects_recheck_20261111/`, `results/point_defects_ablations_20261112/`,
`results/point_defects_seeds_20261114/` and `results/point_defects_architectures_20261115/`.
(The midterm report and the workshop paper of the first study are on the branch `main`.)

```bash
# from the repository root
bash scripts/pilots/recheck_real_defects.sh   # the test evaluation, ~2 h on 4 CPU cores, resumable
python scripts/pilots/finder_ablations.py     # experiments on the finder (after finder_ablations.sh)
python scripts/pilots/finder_seeds.py         # the same settings with three seeds, training stability
python scripts/pilots/finder_architectures.py evaluate --out results/point_defects_architectures_20261115
                                              # transformer and CNN against the EGNN (after the two notebooks)
python paper/make_report_numbers.py           # pd_numbers.tex, pd_table_*.tex, summary.md
python paper/make_report_figures.py           # figures/pd_fig1..5 (or e.g. `make_report_figures.py 3`)
cd paper && latexmk -pdf -outdir=build point_defects_report.tex && cp build/point_defects_report.pdf .
```

A number in the text is a macro (`\pd{found-finder-vacancy}`) defined in `pd_numbers.tex`, so
the text cannot drift from the results; an undefined one prints in red. The pipeline figure
uses one test vacancy stored in `data/pd_report_example.npz` (remade if the file is deleted).
`figures/pd_fig4_network` is the deep learning model (network, one layer, training order).
The ablation table (`pd_table_ablations.tex`, written by `make_report_numbers.py` when all
six settings have three seeds) and its text (`pd_section_ablations.tex`) are read only when
the table exists. The same holds for the stability table and the table of the three finders
(`pd_table_stability.tex`, `pd_table_finders.tex`) and their text (`pd_section_finders.tex`).

Figures are drawn at their printed size (5.5 in wide) with `figstyle.py`: one typeface, a
colour-blind-safe palette, lowercase bold panel letters, vector PDF plus 300-dpi PNG.

| Figure | Content | Data |
|---|---|---|
| `pd_fig1_defects` | the four point defects: the operation, and the glass after relaxation | `data/ka2d_256_point_defects/test.npz` |
| `pd_fig4_network` | the deep learning model: network, one layer, training order | none |
| `pd_fig2_pipeline` | find, correct, minimise, compare, on one test vacancy | `paper/data/pd_report_example.npz` |
| `pd_fig3_results` | found and restored, finder against the three other measures | `paper/data/pd_report_results.json` |
| `pd_fig5_finders` | transformer, CNN and EGNN as finders: gradient at every update, defects found | `results/point_defects_architectures_20261115/`, `results/kaggle_arch_20261115-*/training/*/steps.csv` |
